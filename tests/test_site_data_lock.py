"""The JSON left on GitHub for the scheduled check opens only with the key."""
import io
import subprocess
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ID = "C2-20261228-0724-0547-0199"


def test_locked_and_opens_with_the_key(tmp_path):
    key, cert, repo = tmp_path / "key.pem", tmp_path / "r/config/site-data-cert.pem", tmp_path / "r/scripts"
    cert.parent.mkdir(parents=True), repo.mkdir()
    sh = lambda *a: subprocess.run(a, check=True, capture_output=True)
    sh("openssl", "ecparam", "-name", "prime256v1", "-genkey", "-noout", "-out", str(key))
    sh("openssl", "req", "-new", "-x509", "-key", str(key), "-subj", "/CN=t", "-days", "9", "-out", str(cert))
    (repo / "lock.sh").write_text((ROOT / "scripts/lock_site_data.sh").read_text())
    data = tmp_path / "data"
    (data / "deepsky").mkdir(parents=True)
    (data / "detections.json").write_text(ID * 50)
    (data / "deepsky/a.webp").write_text("x")
    out = tmp_path / "o/site-data.enc"
    sh("bash", str(repo / "lock.sh"), str(data), str(out))
    assert ID.encode() not in out.read_bytes()
    plain = subprocess.run(["openssl", "cms", "-decrypt", "-binary", "-inform", "DER", "-in", str(out), "-inkey", str(key)], check=True, capture_output=True).stdout
    assert tarfile.open(fileobj=io.BytesIO(plain)).getnames() == ["data/detections.json"]
