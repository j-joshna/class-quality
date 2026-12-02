"""8x8 class quality assessor — Streamlit UI.

Upload a recording (or a link) and, optionally, its .vtt transcript. The app returns
Poor / Average / Good / Excellent with timestamped evidence and a setup check.
"""
from __future__ import annotations

import hmac
import os
import time
from concurrent.futures import ThreadPoolExecutor

import streamlit as st

from core import cache, rubric
from core.asr import ASRError, ASRRateLimited, transcribe
from core.ingest import IngestError, cleanup, download_link, new_workdir, save_upload, sha256_bytes
from core.judge import JudgeError, RateLimited, get_secret, run_judge
from core.media import MediaError, extract_audio_chunks, map_keyframes, probe
from core.scoring import SETUP_STUB, score_class
from core.setup_check import analyse_frame, assess_setup, load_reference, quality_complaints
from core.transcript import parse_vtt

st.set_page_config(page_title="8x8 Class Quality", page_icon="🎓", layout="wide")

LABEL_COLOURS = {"Excellent": "#1b7f3b", "Good": "#1f5fbf", "Average": "#c77700", "Poor": "#b3261e"}
SETUP_ICONS = {"ok": "✅", "moderate": "⚠️", "severe": "⛔", "not_assessed": "➖"}


def _secret(name: str) -> str | None:
    try:
        return st.secrets.get(name)
    except Exception:
        return None


def password_gate() -> bool:
    """Fail closed: if APP_PASSWORD is not configured, nobody gets in."""
    expected = _secret("APP_PASSWORD") or os.environ.get("APP_PASSWORD")
    if not expected:
        st.error("APP_PASSWORD is not configured. Add it to the app's secrets.")
        return False
    if st.session_state.get("authed"):
        return True
    with st.form("login"):
        entered = st.text_input("Password", type="password")
        ok = st.form_submit_button("Enter")
    if ok:
        if hmac.compare_digest(entered.encode(), str(expected).encode()):
            st.session_state.authed = True
            st.rerun()
        st.error("Wrong password.")
    return False


def privacy_panel() -> None:
    with st.sidebar.expander("🔒 Privacy: what leaves this server", expanded=True):
        st.markdown(
            "| Data | Where it goes |\n|---|---|\n"
            "| Video | Temp folder on this server, **deleted** after analysis. Never sent anywhere. |\n"
            "| Frames | Analysed in memory here. **Never sent, never stored.** Only numbers are kept. |\n"
            "| Audio | Sent to **Groq** for transcription **only if no .vtt is uploaded**. Never stored. |\n"
            "| Transcript text | Sent to **Google Gemini** (Groq if Gemini is rate limited). Never stored. |\n"
            "| Results | Cached here for 24 h: label, scores, metrics, short quotes. Clear below. |"
        )


# --- pipeline ------------------------------------------------------------------------
def analyse(video_upload, video_link: str, vtt_bytes: bytes | None, status) -> dict:
    t0 = time.time()
    timings, warnings = {}, []
    vtt_sha = sha256_bytes(vtt_bytes) if vtt_bytes else None
    workdir = new_workdir()
    try:
        path, video_sha, info = None, None, None
        if video_upload is not None or video_link:
            status.write("Saving recording…")
            if video_upload is not None:
                path, video_sha, _ = save_upload(video_upload, workdir)
            else:
                path, video_sha, _ = download_link(video_link, workdir)
            timings["save_or_download"] = round(time.time() - t0, 1)

        key = cache.make_key(video_sha, vtt_sha)
        hit = cache.get(key)
        if hit:
            hit["from_cache"] = True
            return hit

        if path is not None:
            info = probe(path)
            status.write(f"Recording: {info['duration_s'] / 60:.0f} min. Sampling keyframes and preparing transcript…")

        def frames_job():
            if info and info["has_video"]:
                t = time.time()
                out = map_keyframes(path, info["duration_s"], analyse_frame)
                timings["frames"] = round(time.time() - t, 1)
                return out
            return []

        def transcript_job():
            if vtt_bytes:
                return parse_vtt(vtt_bytes), None, "vtt"
            if info and info["has_audio"]:
                t = time.time()
                chunks = extract_audio_chunks(path, workdir / "audio", info["duration_s"])
                timings["audio_extract"] = round(time.time() - t, 1)
                t = time.time()
                segs, asr_summary = transcribe(chunks)
                timings["transcription"] = round(time.time() - t, 1)
                return segs, asr_summary, "groq"
            return [], None, "none"

        t = time.time()
        with ThreadPoolExecutor(max_workers=2) as ex:
            f_frames, f_text = ex.submit(frames_job), ex.submit(transcript_job)
            segments, asr_summary, transcript_src = [], None, "none"
            try:
                segments, asr_summary, transcript_src = f_text.result()
            except ASRRateLimited:
                warnings.append("Transcription rate limited, try again later or upload a .vtt. "
                                "Showing setup-only result at Low confidence.")
            except (ASRError, MediaError) as e:
                warnings.append(f"Transcription failed ({e}). Showing setup-only result at Low confidence.")
            frames = f_frames.result()

        status.write("Checking camera, background and lighting…")
        setup = assess_setup(frames, load_reference(), asr_summary, quality_complaints(segments),
                             has_video=bool(info and info["has_video"]))
        del frames

        judged = None
        if segments:
            status.write("Assessing teaching from the transcript…")
            t = time.time()
            try:
                judged = run_judge(segments)
            except RateLimited as e:
                warnings.append(f"{e} Showing setup-only result at Low confidence.")
            except JudgeError as e:
                warnings.append(f"Teaching assessment failed ({e}). Showing setup-only result at Low confidence.")
            timings["judge"] = round(time.time() - t, 1)
        elif not warnings:
            if info and not info["has_audio"] and not vtt_bytes:
                warnings.append("This recording has no audio track, so teaching can't be assessed. "
                                "Upload its .vtt transcript to assess teaching.")
            else:
                warnings.append("No speech found in the transcript; teaching not assessed.")

        low_q = bool(judged and judged["transcript_stats"].get("low_confidence_share", 0) > 0.2)
        calib = rubric.calibration_for(judged["model_id"] if judged else None,
                                       get_secret("GEMINI_LITE_MODEL", rubric.DEFAULT_LITE_MODEL))
        scored = score_class(judged["criteria"] if judged else {}, setup, transcript_low_quality=low_q, calib=calib)
        timings["total"] = round(time.time() - t0, 1)
        result = {
            "judge": judged, "score": scored, "setup": setup, "asr": asr_summary, "media": info,
            "input": {"video": path is not None, "transcript": transcript_src},
            "timings": timings, "warnings": warnings,
            "elapsed_s": round(time.time() - t0, 1), "pipeline_version": rubric.PIPELINE_VERSION,
        }
        # Cache only complete results from the main model; failures and fallbacks are retried next time.
        if not warnings and scored["label"] and judged and judged.get("model_tier") == "primary":
            cache.put(key, result)
        return result
    finally:
        cleanup(workdir)


# --- rendering -----------------------------------------------------------------------
def render_evidence(ev: dict) -> None:
    icon = "✅" if ev.get("polarity") == "positive" else "⚠️"
    st.markdown(f"{icon} **[{ev['timestamp']}]** · {ev.get('quote_language') or ''}")
    st.markdown(f"> {ev.get('quote', '')}")
    st.caption(ev.get("english_explanation", ""))


def render_setup(setup: dict, weight: float) -> None:
    status = setup.get("status", "not_assessed")
    score = f"{setup['score']:.0f}/5" if setup.get("score") is not None else "N/A"
    with st.expander(f"Camera, background & lighting — {score} {SETUP_ICONS[status]} (display only, not in label)",
                     expanded=status in ("moderate", "severe")):
        if setup.get("note"):
            st.caption(setup["note"])
        for i in setup.get("issues", []):
            times = f" At: {', '.join(i['times'])}" if i.get("times") else ""
            {"severe": st.error, "moderate": st.warning}.get(i["severity"], st.info)(i["text"] + times)
        if status == "ok":
            st.success("No setup problems found.")
        m = setup.get("metrics", {})
        if m:
            st.caption(" · ".join(f"{k.replace('_', ' ')}: {v:.0%}" if isinstance(v, float) and v <= 1 and "share" in k
                                  else f"{k.replace('_', ' ')}: {v}" for k, v in m.items() if v is not None))


def render_result(res: dict) -> None:
    sc, jd, setup = res["score"], res.get("judge"), res.get("setup") or SETUP_STUB
    for w in res.get("warnings", []):
        st.warning(w)
    label = sc["label"]
    c1, c2, c3 = st.columns([2, 1, 1])
    if label:
        c1.markdown(f"<div style='font-size:2.4rem;font-weight:700;color:{LABEL_COLOURS[label]}'>{label}</div>",
                    unsafe_allow_html=True)
    else:
        c1.markdown(f"### {sc.get('not_assessed_message') or 'Teaching not assessed — try again'}")
    c2.metric("Weighted score (1–5)", sc["weighted_score"] if sc["weighted_score"] is not None else "—")
    c3.metric("Confidence", sc["confidence"])

    st.markdown(f"**Setup (advisory, not scored):** {SETUP_ICONS[sc['setup_status']]} "
                f"{sc['setup_status'].replace('_', ' ')}")
    if sc.get("calibration_note"):
        st.info(sc["calibration_note"])
    if sc["confidence_reasons"]:
        st.caption("Confidence notes: " + " ".join(sc["confidence_reasons"]))
    if jd:
        for note in jd.get("notes", []):
            st.info(note)
        if jd.get("summary"):
            st.write(jd["summary"])

    st.subheader("Criteria")
    for c in rubric.CRITERIA:
        if c.source == "local":
            render_setup(setup, rubric.weight(c.id))
            continue
        cr = (jd or {}).get("criteria", {}).get(c.id) or {"score": None, "na_reason": "No transcript.",
                                                          "rationale": "", "evidence": []}
        head = f"{cr['score']}/5" if cr["score"] is not None else "N/A"
        w = sc.get("weights_used", {}).get(c.id)
        with st.expander(f"{c.name} — {head}" + (f" (weight {w:.0%})" if w else ""), expanded=cr["score"] is not None):
            if cr["score"] is None:
                st.caption(f"N/A: {cr['na_reason']}")
            if cr.get("capped"):
                st.caption(cr["capped"])
            if cr.get("rationale"):
                st.write(cr["rationale"])
            for ev in cr["evidence"]:
                render_evidence(ev)

    if jd and jd.get("recommendations"):
        st.subheader("Recommendations")
        for r in jd["recommendations"]:
            st.markdown(f"- {r}")

    with st.expander("Details"):
        src = res.get("input", {})
        tm = res.get("timings", {})
        order = [("save_or_download", "Save/download upload"), ("audio_extract", "Audio extract"),
                 ("transcription", "Transcription (Groq)"), ("frames", "Keyframes + setup"),
                 ("judge", "Judge (LLM)"), ("total", "Total")]
        st.markdown("| Stage | Seconds |\n|---|---|\n" + "\n".join(
            f"| {name} | {tm[k] if k in tm else '—'} |" for k, name in order))
        st.caption("Audio extract/transcription and keyframes run in parallel, so stages overlap. "
                   "Browser upload time happens before the app receives the file and is not included."
                   + (" Result from cache." if res.get("from_cache") else ""))
        st.write(f"Pipeline v{res['pipeline_version']} · Cut-offs {sc.get('thresholds')} from "
                 f"{sc.get('calibration_file') or 'defaults'} · Weights used {sc.get('weights_used')}")
        if jd and jd.get("attempts"):
            st.write("Judge attempts: " + " → ".join(jd["attempts"]))
        st.write(f"Transcript source: {src.get('transcript', '—')}")
        if res.get("asr"):
            a = res["asr"]
            st.write(f"ASR: {a['model']} · languages per chunk: "
                     f"{', '.join(str(c['language']) for c in a['chunks'])} · audio format: {', '.join(a['formats'])}")
        if jd:
            stats = jd["transcript_stats"]
            st.write(f"Judge: {jd['model_used']} · {stats['words']} words · Malayalam share "
                     f"{stats['malayalam_ratio']:.0%}" + (" · middle shortened" if jd.get("transcript_compacted") else ""))
            if jd.get("rejected_evidence"):
                st.write(f"{len(jd['rejected_evidence'])} quote(s) dropped (not found in transcript):")
                st.json(jd["rejected_evidence"], expanded=False)


def main() -> None:
    st.title("8x8 Class Quality Assessor")
    if not password_gate():
        return
    privacy_panel()
    if st.sidebar.button("Clear cache"):
        n = cache.clear()
        st.session_state.pop("last", None)
        st.sidebar.success(f"Cleared {n} cached result(s).")
    cache.purge_expired()

    src = st.radio("Recording", ["Upload file", "Link (Google Drive or direct)"], horizontal=True)
    video_upload, video_link = None, ""
    if src == "Upload file":
        video_upload = st.file_uploader("Class recording", type=["mp4", "mkv", "mov", "webm", "m4v"])
    else:
        video_link = st.text_input("Link to the recording")
    vtt = st.file_uploader("Transcript (.vtt), optional — if given, no audio is sent anywhere", type=["vtt"])
    st.caption("You can also upload only a .vtt to assess teaching without the video.")

    if st.button("Assess class", type="primary", disabled=not (video_upload or video_link or vtt)):
        try:
            with st.status("Assessing class…", expanded=True) as status:
                res = analyse(video_upload, video_link, vtt.getvalue() if vtt else None, status)
                status.update(label=f"Done in {res['elapsed_s']} s" + (" (cached)" if res.get("from_cache") else ""),
                              state="complete", expanded=False)
            st.session_state.last = res
        except (IngestError, MediaError) as e:
            st.error(str(e))
        except ValueError as e:
            st.error(f"Could not read transcript: {e}")
    if st.session_state.get("last"):
        render_result(st.session_state.last)


main()
