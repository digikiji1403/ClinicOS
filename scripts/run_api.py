import ipaddress
import os

import uvicorn
from dotenv import load_dotenv

load_dotenv()


def main():
    """Run ClinicOS on loopback unless the operator explicitly overrides it."""
    host = os.getenv("CLINICOS_HOST", "127.0.0.1").strip()
    try:
        is_loopback = host.lower() == "localhost" or ipaddress.ip_address(host).is_loopback
    except ValueError:
        is_loopback = False
    allow_public = os.getenv("CLINICOS_ALLOW_PUBLIC_BIND", "").lower() in {"1", "true", "yes"}
    if not is_loopback and not allow_public:
        raise SystemExit(
            "Refusing a non-loopback bind. Keep CLINICOS_HOST=127.0.0.1, or set "
            "CLINICOS_ALLOW_PUBLIC_BIND=1 only behind an authenticated access layer."
        )
    uvicorn.run(
        "app.main:app",
        host=host,
        port=int(os.getenv("CLINICOS_PORT", "8000")),
        reload=os.getenv("CLINICOS_RELOAD", "1").lower() in {"1", "true", "yes"},
    )


if __name__ == "__main__":
    main()
