"""
Peluncur satu-perintah untuk aplikasi StrokeSight.
Berada di root project, dapat dijalankan dari direktori mana saja:
    python run.py

Fungsi:
1. Memeriksa file .env (memberi peringatan ramah jika belum ada).
2. Memeriksa artefak model di /models; jika belum tersedia, menjalankan src/train.py otomatis.
3. Memeriksa frontend/node_modules; jika belum ada, menjalankan npm install otomatis.
4. Menjalankan backend FastAPI (uvicorn) dan frontend Vite (npm run dev) secara bersamaan.
5. Menghentikan kedua proses dengan rapi saat pengguna menekan Ctrl+C.
"""

import os
import platform
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_FILE = PROJECT_ROOT / "data" / "healthcare-dataset-stroke-data.csv"
MODELS_DIR = PROJECT_ROOT / "models"
BACKEND_DIR = PROJECT_ROOT / "backend"
FRONTEND_DIR = PROJECT_ROOT / "frontend"
ENV_FILE = PROJECT_ROOT / ".env"
ENV_EXAMPLE = PROJECT_ROOT / ".env.example"

REQUIRED_ARTIFACTS = [
    "knn_model.joblib",
    "rf_model.joblib",
    "xgb_model.joblib",
    "shap_bundle.joblib",
    "metrics.json",
]


def get_python_executable() -> str:
    """Memilih Python dari virtual environment proyek jika tersedia, atau sys.executable."""
    is_windows = platform.system() == "Windows"
    venv_python = (
        PROJECT_ROOT / "venv" / "Scripts" / "python.exe"
        if is_windows
        else PROJECT_ROOT / "venv" / "bin" / "python"
    )
    if venv_python.exists():
        return str(venv_python)
    return sys.executable


def get_npm_command() -> str:
    """Mengembalikan nama perintah npm yang aman di Windows, macOS, dan Linux."""
    if platform.system() == "Windows":
        return shutil.which("npm.cmd") or "npm.cmd"
    return shutil.which("npm") or "npm"


def check_env_file() -> None:
    """Memberi peringatan ramah jika .env belum dibuat dari .env.example."""
    if not ENV_FILE.exists():
        print("[Peringatan] File .env belum ditemukan di root project.")
        if ENV_EXAMPLE.exists():
            print(
                "  Chatbot tetap dapat berjalan dalam mode fallback FAQ.\n"
                "  Untuk mengaktifkan LLM penuh, salin .env.example menjadi .env "
                "lalu isi LLM_API_KEY Anda.\n"
            )


def ensure_models_ready(python_exe: str) -> None:
    """Melatih model secara otomatis jika artefak di /models belum lengkap."""
    missing = [f for f in REQUIRED_ARTIFACTS if not (MODELS_DIR / f).exists()]
    if not missing:
        print("[OK] Model terkalibrasi ditemukan di /models.")
        return

    if not DATA_FILE.exists():
        print(f"[Error] Dataset tidak ditemukan di: {DATA_FILE}")
        sys.exit(1)

    print(f"[Info] Artefak model belum lengkap ({', '.join(missing)}).")
    print("[Info] Menjalankan training model otomatis (src/train.py)...")
    subprocess.run(
        [python_exe, str(PROJECT_ROOT / "src" / "train.py")],
        cwd=str(PROJECT_ROOT),
        check=True,
    )
    print("[OK] Training selesai dan artefak tersimpan di /models.\n")


def ensure_frontend_deps(npm_cmd: str) -> None:
    """Menjalankan npm install otomatis jika folder node_modules belum ada."""
    node_modules = FRONTEND_DIR / "node_modules"
    if node_modules.exists():
        print("[OK] Dependensi frontend (node_modules) sudah tersedia.")
        return

    print("[Info] node_modules belum ada. Menjalankan npm install di /frontend...")
    subprocess.run([npm_cmd, "install"], cwd=str(FRONTEND_DIR), check=True)
    print("[OK] Instalasi dependensi frontend selesai.\n")


def terminate_process(proc: subprocess.Popen | None, name: str) -> None:
    """Menghentikan proses anak secara bersih lintas OS."""
    if proc is None or proc.poll() is not None:
        return
    print(f"[Stop] Menghentikan {name}...")
    try:
        if platform.system() == "Windows":
            proc.terminate()
        else:
            proc.send_signal(signal.SIGINT)
        proc.wait(timeout=5)
    except Exception:
        proc.kill()


def main() -> None:
    print("==========================================")
    print("        StrokeSight App Launcher          ")
    print("==========================================")

    python_exe = get_python_executable()
    npm_cmd = get_npm_command()

    check_env_file()
    ensure_models_ready(python_exe)
    ensure_frontend_deps(npm_cmd)

    backend_host = os.getenv("BACKEND_HOST", "127.0.0.1")
    backend_port = os.getenv("BACKEND_PORT", "8000")

    backend_proc = None
    frontend_proc = None

    try:
        print(f"[Start] Menyalakan Backend FastAPI di http://{backend_host}:{backend_port} ...")
        backend_proc = subprocess.Popen(
            [
                python_exe,
                "-m",
                "uvicorn",
                "main:app",
                "--host",
                backend_host,
                "--port",
                str(backend_port),
            ],
            cwd=str(BACKEND_DIR),
        )

        print("[Start] Menyalakan Frontend Vite di http://localhost:5173 ...")
        frontend_proc = subprocess.Popen(
            [npm_cmd, "run", "dev"],
            cwd=str(FRONTEND_DIR),
        )

        print("\n------------------------------------------")
        print(f"  Backend API : http://{backend_host}:{backend_port}/docs")
        print("  Frontend UI : http://localhost:5173")
        print("  Tekan Ctrl+C untuk menghentikan kedua server.")
        print("------------------------------------------\n")

        while True:
            if backend_proc.poll() is not None:
                print("[Error] Proses backend berhenti tidak terduga.")
                break
            if frontend_proc.poll() is not None:
                print("[Error] Proses frontend berhenti tidak terduga.")
                break
            time.sleep(0.6)

    except KeyboardInterrupt:
        print("\n[Info] Menerima Ctrl+C, mematikan layanan...")
    finally:
        terminate_process(frontend_proc, "Frontend Vite")
        terminate_process(backend_proc, "Backend FastAPI")
        print("[Selesai] Semua proses StrokeSight telah dihentikan.")


if __name__ == "__main__":
    main()
