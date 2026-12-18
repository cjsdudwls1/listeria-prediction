# 읽기만(CPU, 스레드 2, GPU 안 씀): 최종 판 저장 모델(model_refit·fold1~3)의 범주 임베딩 seen 버퍼
# (가중치 학습 행에 나온 범주 번호 = True)를 꺼내 JSON 으로 냄.
# 결과는 같은 폴더 seen_srv.json 으로 씀.
import sys, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[2]          # 리스테리아 폴더
OUT_FILE = pathlib.Path(__file__).resolve().parent / "seen_srv.json"
_LINES = []


def emit(*a):
    """원래 표준출력으로만 내던 줄 — 화면에도 내고 OUT_FILE 에도 씀."""
    s = " ".join(str(x) for x in a)
    print(s)
    _LINES.append(s)


import os, json
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import torch
torch.set_num_threads(2)
base = ROOT / "05_최종모델" / "개별보고서_3-0-LSTM"
out = {}
for s in ["fold1", "fold2", "fold3", "refit"]:
    p = torch.load(base / f"model_{s}", map_location="cpu", weights_only=True)
    sd = None
    for k in ("state_dict", "net_state", "model_state", "state"):
        if k in p and isinstance(p[k], dict):
            sd = p[k]
            break
    if sd is None:
        for k, v in p.items():
            if isinstance(v, dict) and any("seen" in str(kk) for kk in v.keys()):
                sd = v
                break
    r = {"es_rows_md5": (p.get("fit_info") or {}).get("es_rows_md5")}
    for k, v in (sd or {}).items():
        if "seen" in k:
            r[k] = {"n": int(v.numel()), "true": int(v.sum().item()),
                    "false_idx": [int(i) for i in (~v).nonzero().flatten().tolist()]}
    out[s] = r
emit(json.dumps(out))

OUT_FILE.write_text("\n".join(_LINES) + "\n", encoding="utf-8")
print("저장:", OUT_FILE)
