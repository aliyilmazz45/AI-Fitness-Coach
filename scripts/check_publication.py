"""Inspect staged Git blobs before a public commit; never print matched secrets."""
import json
from pathlib import Path,PurePosixPath
import re
import subprocess

ROOT=Path(__file__).resolve().parents[1]
ROOT_FILES={".gitignore",".gitattributes","README.md","Baslat.cmd","requirements.txt",
            "requirements-runtime.txt","requirements-runtime-lock.txt"}
SPECIAL={"docs/DEVELOPMENT.md","docs/DATA_SOURCES.md","docs/PUBLIC_STATUS.md","docs/USER_GUIDE.md","data/README.md",
         "models/README.md","assets/ghosts/README.md","tests/test_cases.csv",
         "models/rep_form_d79/form_models.json","models/live_recognition_d79/model.json",
         "models/rep_form_d79/form_sequence.json"}
# Exported JSON runtime models are larger than ordinary public text.
LARGE_TEXT_LIMITS={"models/rep_form_d79/form_models.json":1_000_000,
                   "models/live_recognition_d79/model.json":1_000_000,
                   "models/rep_form_d79/form_sequence.json":2_000_000}
RULES={
    "credential_token":r"(?:github_pat_[A-Za-z0-9_]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9_-]{24,})",
    "private_key":r"-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----",
    "signed_or_credential_url":r"(?:X-Amz-(?:Credential|Signature)=|[?&](?:api_key|token|signature|access_token)=)",
    "personal_email":r"[A-Za-z0-9._%+-]+@(?:gmail\.com|hotmail\.com|outlook\.com|ogrenci\.[A-Za-z0-9.-]+)",
    "user_specific_absolute_path":r"(?:[A-Za-z]:[\\/](?:Users|home)[\\/](?:LENOVO|agent)|/" + r"Users/[^/\s]+/)",
}


def allowed(path):
    if path in ROOT_FILES or path in SPECIAL: return True
    p=PurePosixPath(path)
    if any(part.startswith(".") and part!=".gitkeep" for part in p.parts): return False
    if p.name==".gitkeep" and p.parts[0] in {"src","scripts","tests"}: return True
    if p.parts[0] in {"src","scripts","tests"}: return p.suffix==".py"
    if p.parts[0]=="configs": return p.suffix==".json" and p.name!="downloads.json"
    return False


def main():
    paths=subprocess.check_output(["git","diff","--cached","--name-only","--diff-filter=ACMR","-z"],cwd=ROOT).decode().split("\0")
    paths=[p for p in paths if p]
    failures=[]; total=0
    if not paths: failures.append({"path":"","reason":"no_staged_files"})
    for path in paths:
        if not allowed(path): failures.append({"path":path,"reason":"outside_public_allowlist"}); continue
        data=subprocess.check_output(["git","show",":"+path],cwd=ROOT)
        total+=len(data)
        if len(data)>LARGE_TEXT_LIMITS.get(path,300000): failures.append({"path":path,"reason":"unexpectedly_large_public_text"})
        try: text=data.decode("utf-8-sig")
        except UnicodeError:
            failures.append({"path":path,"reason":"binary_or_non_utf8_content"}); continue
        for name,pattern in RULES.items():
            if re.search(pattern,text,re.I): failures.append({"path":path,"reason":name})
    result={"passed":not failures,"files":len(paths),"total_staged_bytes":total,
            "scope":"allowlist and common secret-pattern check; staged Git content only",
            "failures":failures,"staged_paths":paths}
    target=ROOT/"results/publication_check.json"
    target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k!="staged_paths"},indent=2))
    if failures: raise SystemExit(1)


if __name__=="__main__":
    main()
