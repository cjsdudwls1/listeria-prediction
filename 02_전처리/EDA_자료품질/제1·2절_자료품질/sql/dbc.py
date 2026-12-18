# 공용 접속 도우미: s0_db_extract.connect 로만 접속(읽기 전용 세션 확인). 접속 정보는 출력·저장하지 않음
import importlib.util, json, sys
from pathlib import Path
from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[4]   # 묶음 뿌리(리스테리아 폴더)
V = ROOT
_spec = importlib.util.spec_from_file_location("ex", V / "04_본실험/코드/scripts/s0_db_extract.py")
ex = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(ex)
ex.STATEMENT_TIMEOUT_MS = 900000
def connect():
    return ex.connect(dotenv_values(V / "데이터/.env"))
OUT = Path(__file__).parent
def save(name, obj):
    (OUT / f"{name}.json").write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
