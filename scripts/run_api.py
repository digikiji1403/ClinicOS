import os

import uvicorn


def main():
    """Run ClinicOS on loopback unless the operator explicitly overrides it."""
    host = os.getenv("CLINICOS_HOST", "127.0.0.1").strip()
    if host in {"0.0.0.0", "::"} and os.getenv("CLINICOS_ALLOW_PUBLIC_BIND", "").lower() not in {"1", "true", "yes"}:
        raise SystemExit(
            "Refusing a public bind. Set CLINICOS_ALLOW_PUBLIC_BIND=1 only when "
            "you understand the exposure and have an authenticated access layer."
        )
    uvicorn.run(
        "app.main:app",
        host=host,
        port=int(os.getenv("CLINICOS_PORT", "8000")),
        reload=os.getenv("CLINICOS_RELOAD", "1").lower() in {"1", "true", "yes"},
    )


if __name__ == "__main__":
    main()
