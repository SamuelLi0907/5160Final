import json
from pathlib import Path
import streamlit as st

from phishing_triage import (
    MAX_EMAIL_CHARS,
    MAX_SUBJECT_CHARS,
    MAX_URL_CHARS,
    Assessment,
    Candidate,
    as_url,
    assess,
    defang,
    extract_urls,
    load_classifier,
    combined_risk,
    positive_scores,
)


EMAIL_MODEL = Candidate(
    "FoldedMoon/5160Final-email-bilingual", "591e23392deab2b8cb1eb8bef3d8af3e79409b02",
    "legitimate", "phishing", 256,
)
URL_MODEL = Candidate(
    "FoldedMoon/5160Final-url", "d344971f9d8af566ea1226acdf28a4c90c3facae",
    "benign", "risky", 128,
)


EMAIL_THRESHOLDS = (0.995, 0.9981)
URL_THRESHOLDS = (0.95, 0.98)
EMAIL_CHECKPOINT = "retrain-bilingual-20261208"
URL_CHECKPOINT = "master-20261205-url"


@st.cache_resource
def classifier(candidate: Candidate, local_name: str):
    local = Path(__file__).resolve().parent / "models" / local_name
    return load_classifier(candidate, device=-1, local_path=local if local.is_dir() else None)


def check(candidate: Candidate, texts: list[str], local_name: str,
          thresholds: tuple[float, float]) -> list[Assessment]:
    if not texts:
        return []
    try:
        model = classifier(candidate, local_name)
        return [assess(score, *thresholds) for score in positive_scores(model, candidate, texts)]
    except Exception:
        # Keep the other branch available and avoid exposing user input in errors.
        return [Assessment("Unknown") for _ in texts]


def main() -> None:
    st.set_page_config(page_title="Email and URL Triage")
    root = Path(__file__).resolve().parent
    languages = ["English", "简体中文"]
    locale = st.selectbox("Language / 语言", languages)
    column = languages.index(locale)
    strings = {key: values[column] for key,values in json.loads((root/"ui_strings.json").read_text(encoding="utf-8")).items()}
    st.title(strings["title"])
    st.caption(strings["scope"])
    with st.form("triage"):
        subject = st.text_input(strings["subject"], max_chars=MAX_SUBJECT_CHARS)
        body = st.text_area(strings["body"], max_chars=MAX_EMAIL_CHARS)
        standalone = st.text_input(strings["url"], max_chars=MAX_URL_CHARS)
        submitted = st.form_submit_button(strings["submit"], type="primary")
    if not submitted:
        return
    text = "\n\n".join(part.strip() for part in (subject, body) if part.strip())
    if not (text or standalone.strip()):
        st.warning(strings["empty"])
        return

    urls, clipped = extract_urls(text)
    if standalone.strip():
        urls = list(dict.fromkeys([standalone.strip(), *urls]))
    valid, invalid = [], []
    for url in urls:
        try:
            valid.append(as_url(url))
        except ValueError:
            invalid.append(url)

    with st.spinner(strings["busy"]):
        email = check(EMAIL_MODEL, [text[:MAX_EMAIL_CHARS]] if text else [],
                      EMAIL_CHECKPOINT, EMAIL_THRESHOLDS)
        url_results = check(URL_MODEL, valid, URL_CHECKPOINT, URL_THRESHOLDS)

    risk = combined_risk(email[0] if email else None, url_results,
                         incomplete=clipped or bool(invalid))
    st.subheader(f"{strings['overall']} · {strings[risk]}")
    st.write(strings[risk.lower()+"_advice"])
    st.write(f"{strings['email']} · {strings[email[0].state if email else 'na']}")
    if email and email[0].score is not None:
        st.caption(f"{strings['score']} {email[0].score:.6f} · {strings['limits']}")
    if urls:
        rows = [
            {"URL": defang(url), strings["risk"]: strings[result.state], strings["score"]: result.score}
            for url, result in zip(valid, url_results, strict=True)
        ]
        rows.extend({"URL": defang(url), strings["risk"]: strings["Unknown"], strings["score"]: None} for url in invalid)
        st.dataframe(rows, hide_index=True, column_config={
            "URL": st.column_config.TextColumn(),
            strings["score"]: st.column_config.NumberColumn(format="%.6f"),
        })
    else:
        st.write(f"URL · {strings['na']}")
    if clipped:
        st.warning(strings["clipped"])
    if any(result.state == "Unknown" for result in email + url_results):
        st.warning(strings["failed"])
    st.caption(f"{EMAIL_MODEL.repo}@{EMAIL_MODEL.revision[:12]} · "
               f"{URL_MODEL.repo}@{URL_MODEL.revision[:12]}")


if __name__ == "__main__":
    main()
