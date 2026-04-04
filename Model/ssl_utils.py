"""
Generate a self-signed SSL certificate so Flask can serve HTTPS.
Phones require HTTPS to access the camera (getUserMedia).

The cert is generated once and cached in the project folder.
On first run it takes ~1 second. After that it's instant.
"""

from __future__ import annotations

import datetime
import ipaddress
from pathlib import Path


def ensure_cert(cert_path: Path, key_path: Path, ip: str) -> None:
    """
    Create cert_path + key_path if they don't already exist.
    The cert includes the local IP as a Subject Alternative Name (SAN)
    so the phone trusts it for that specific IP.
    """
    if cert_path.exists() and key_path.exists():
        return  # already generated

    try:
        from cryptography import x509
        from cryptography.hazmat.backends import default_backend
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import rsa
        from cryptography.x509.oid import NameOID
    except ImportError:
        raise ImportError(
            "Run: pip install cryptography   — needed to generate the HTTPS certificate."
        )

    print(f"Generating self-signed SSL certificate for {ip} ...")

    # ── private key ──────────────────────────────────────────────────────────
    key = rsa.generate_private_key(
        public_exponent=65537,
        key_size=2048,
        backend=default_backend(),
    )

    # ── certificate ──────────────────────────────────────────────────────────
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, ip)])

    san_entries: list = [x509.DNSName("localhost")]
    try:
        san_entries.append(x509.IPAddress(ipaddress.IPv4Address(ip)))
    except Exception:
        pass

    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(datetime.datetime.utcnow())
        .not_valid_after(datetime.datetime.utcnow() + datetime.timedelta(days=825))
        .add_extension(x509.SubjectAlternativeName(san_entries), critical=False)
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .sign(key, hashes.SHA256(), default_backend())
    )

    # ── write files ───────────────────────────────────────────────────────────
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    key_path.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.TraditionalOpenSSL,
            serialization.NoEncryption(),
        )
    )
    print(f"  cert → {cert_path.name}")
    print(f"  key  → {key_path.name}")
