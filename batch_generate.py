#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""D1/D2 文生图批量调用骨架 v1（2026-11-30，双后端）

干什么：读 prompts 列表 -> 循环 -> 调文生图 API -> 落盘 PNG -> 写成本账本。

两个后端（--backend 切换）：
    bailian（默认）：阿里云百炼 DashScope，直连 qwen-image-3.0。
        - 人民币结算，支付宝/微信原生支持；新用户有免费额度（⚠️ 仅华北2北京地域，
          90 天有效，2026-11-15 起部分模型停发新额度，以控制台显示为准）。
        - 纯 HTTP 调用，**不需要装任何 SDK**。Key 放 .env 的 DASHSCOPE_API_KEY。
        - 2026-11-30 实测确认：Comfy 的 Stripe 结账在「国家=中国」下不出现支付宝/微信，
          故 D1/D2 文生图改走本后端；D18 的「Python 提交工作流」仍可用 --backend comfy。
    comfy：Comfy Router API（api.comfy.org），无订阅、纯按量扣工作区积分。
        - 需要 COMFY_API_KEY + 积分余额 > 0 + 先装 SDK：
          E:\\anaconda3\\python.exe -m pip install "comfy-sdk>=0.3.0"

用法：
    空跑（不发请求不花钱，检查 payload 与账本预览）：
        E:\\anaconda3\\python.exe batch_generate.py --dry-run
    真跑 1 条：
        E:\\anaconda3\\python.exe batch_generate.py --project D2 --prompts prompts_D2.csv --limit 1

纪律（资料包 A §A.0）：
    - 同参数最多重试 2 次；4xx 类明确错误不重试。
    - 每次调用都写账本；失败必须记原因（取废卡清单原词或报错码）。
    - Key 只从同目录 .env 读，永不写进本文件、永不进公开仓库。
"""
import argparse
import csv
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent          # portfolio_public/05_代码仓库
ROOT = REPO.parents[1]                          # AI 视频学习
LEDGER = ROOT / "做计划" / "账本与看板" / "cost_ledger.csv"
LEDGER_DIR = ROOT / "做计划" / "账本与看板"
OUT_DIR = ROOT / "portfolio_private" / "10_未发布新作品"

COMFY_MODEL_DEFAULT = "qwen/qwen-image-3.0"     # 已在 Comfy 官方模型页核实存在（2026-11-28）
BAILIAN_MODEL_DEFAULT = "qwen-image-3.0"        # 百炼直连同一模型（help.aliyun.com 2026-11 核实）
BAILIAN_BASE_DEFAULT = "https://dashscope.aliyuncs.com/api/v1"   # 华北2（北京），免费额度仅此地
SIZE_DEFAULT = "768_1344"                       # 竖屏 9:16；CLI 一律下划线形式，后端内部转换
IMAGE_UNIT_PRICE = 0.2                          # 元/张参考口径：媒体口径 0.18 / 百炼原价口径 0.25，
                                                # ⚠️ 单源待校验，跑前以控制台计费页复核，--price 可覆盖
MAX_RETRIES = 2                                 # 同参数最多重试 2 次


class NonRetryableError(Exception):
    """4xx 类明确错误：重试无意义，直接抛出。"""


def load_env(path: Path = REPO / ".env") -> dict:
    """极简 .env 解析，不引第三方依赖。只读键值，不打印值。"""
    env = {}
    if not path.exists():
        return env
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip().lstrip("\ufeff")
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        env[k.strip()] = v.strip()
    return env


def read_prompts(path: Path) -> list:
    """prompts csv 列：镜号,景别,提示词,负向词,seed[,尺寸,提示词版本]"""
    with open(path, newline="", encoding="utf-8-sig") as f:
        return [r for r in csv.DictReader(f) if (r.get("提示词") or "").strip()]


def build_payload(prompt: str, neg: str, seed: int, size: str, backend: str) -> dict:
    """两个后端的请求体结构相同（input.messages + parameters），仅 size 分隔符不同：
    Comfy schema 用 宽_高（768_1344），百炼文档用 宽*高（768*1344）。
    input.messages 必须恰好 1 条 role=user；文生图 content 只放一个 text。"""
    size_fmt = size.replace("_", "*") if backend == "bailian" else size
    return {
        "input": {"messages": [{"role": "user", "content": [{"text": prompt}]}]},
        "parameters": {
            "n": 1,
            "seed": seed,
            "size": size_fmt,
            "watermark": False,
            "prompt_extend": False,   # 关掉智能改写：要的是"我写的提示词"原样生效，便于对照实验
            "negative_prompt": neg,
        },
    }


def extract_image_url(result: dict):
    """成功输出在 output.choices[].message.content[].image（两后端同构）；链接 24 小时有效，立刻下载。
    注意：content 元素只带 text 不带 image 时 = 没产出资产，不能当作成功。"""
    out = (result or {}).get("output") or {}
    for ch in out.get("choices") or []:
        for item in ((ch.get("message") or {}).get("content") or []):
            if isinstance(item, dict) and item.get("image"):
                return item["image"]
    return None


def bailian_call(api_key: str, model: str, payload: dict, base_url: str) -> dict:
    """百炼同步 HTTP 调用（官方 curl 示例同构），不装 SDK。"""
    url = base_url.rstrip("/") + "/services/aigc/multimodal-generation/generation"
    body = dict(payload)
    body["model"] = model
    req = urllib.request.Request(
        url, data=json.dumps(body).encode("utf-8"),
        headers={"Authorization": "Bearer " + api_key, "Content-Type": "application/json"},
        method="POST")
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:300]
        if 400 <= exc.code < 500:
            raise NonRetryableError("HTTP %d: %s" % (exc.code, detail)) from None
        raise RuntimeError("HTTP %d: %s" % (exc.code, detail)) from None


def explain_error(exc: Exception, backend: str) -> str:
    """把报错翻译成人话（D1 下午"读懂报错"用的对照表）。"""
    s = str(exc)
    if backend == "bailian":
        if "DataInspectionFailed" in s:
            return ("内容审核拦截：prompt 或负向词里有敏感词。改写措辞（换同义描述、去掉人名/品牌），"
                    "不要原样重试。")
        if "InvalidApiKey" in s or "401" in s:
            return ("Key 无效：检查 .env 的 DASHSCOPE_API_KEY；并确认 Key 是**华北2（北京）**地域的——"
                    "各地域 Key 不通用。")
        if "Throttling" in s or "429" in s:
            return "限流：等一会儿再试，别连着重试。"
        if "Arrearage" in s or "balance" in s.lower() or "insufficient" in s.lower():
            return ("欠费/余额不足：去百炼控制台充值（支付宝可用）。想零成本可先开「免费额度用完即停」，"
                    "额度耗尽自动停、不会意外扣费。")
        if "AccessDenied" in s or "free quota" in s.lower():
            return ("免费额度不可用或已耗尽：控制台 → 模型广场看该模型剩余额度；"
                    "或换 --model qwen-image-2.1-turbo（更便宜的档）。")
        if "404" in s or "ModelNotFound" in s or "model" in s.lower() and "not" in s.lower():
            return "模型 id 不存在：去百炼模型广场确认真实 id，不要硬编。"
        return f"未分类报错，原文：{s}"
    # comfy 分支
    if "402" in s or "insufficient_credits" in s:
        return ("402 积分不足：Router 按量扣工作区积分，余额为 0 就跑不动。"
                "去 platform.comfy.org 充值积分（⚠️ 充值不退款，先估价再充），不需要订订阅套餐。"
                "⚠️ 2026-11-30 实测：Stripe 结账在「国家=中国」下不提供支付宝/微信，国内支付走不通时改用 --backend bailian。")
    if "401" in s or "403" in s or "invalid_api_key" in s:
        return "401/403 Key 无效：检查 .env 里 COMFY_API_KEY 是否完整（形如 comfyui-...，创建时只显示一次）。"
    if "422" in s:
        return "422 请求体被 Router 拒了（没到模型方）：对照官方 schema 检查字段名/取值范围，例如 size 像素面积要在 512x512 到 2560x2560 之间。"
    if "429" in s or "rate_limited" in s:
        return "429 限流：等 Retry-After 再试，别立刻重试烧重试次数。"
    if "404" in s or "unknown_model" in s:
        return "404 模型 id 不存在：去 docs.comfy.org 模型列表页确认真实 id，不要硬编。"
    return f"未分类报错，原文：{s}"


def append_ledger(**kw):
    sys.path.insert(0, str(LEDGER_DIR))
    import log_cost
    log_cost.append_row(path=str(LEDGER), **kw)


def run_one(backend, client, api_key, model, payload, base_url):
    """提交并拿结果。失败最多重试 MAX_RETRIES 次；4xx 明确错误不重试。"""
    last = None
    for _ in range(MAX_RETRIES + 1):
        try:
            if backend == "bailian":
                return bailian_call(api_key, model, payload, base_url), None
            return client.models.run(model, payload), None
        except NonRetryableError as exc:
            return None, exc
        except Exception as exc:          # noqa: BLE001 骨架阶段先粗粒度兜住，D11 再细分
            last = exc
            time.sleep(2)
    return None, last


def main():
    ap = argparse.ArgumentParser(description="D1/D2 文生图批量调用骨架（双后端）")
    ap.add_argument("--backend", choices=["bailian", "comfy"], default="bailian",
                    help="bailian=阿里云百炼直连（默认，国内支付无障碍）；comfy=Comfy Router API")
    ap.add_argument("--project", default="D1", help="账本里的项目缩写；D2 参数实验传 D2")
    ap.add_argument("--prompts", default=str(REPO / "prompts_D1.csv"))
    ap.add_argument("--model", default=None, help="不传则按后端取默认：bailian=qwen-image-3.0 / comfy=qwen/qwen-image-3.0")
    ap.add_argument("--size", default=SIZE_DEFAULT, help="下划线形式 宽_高；百炼后端内部转成 宽*高")
    ap.add_argument("--price", type=float, default=IMAGE_UNIT_PRICE)
    ap.add_argument("--out", default=str(OUT_DIR / "D1_首跑"))
    ap.add_argument("--limit", type=int, default=None, help="只跑前 N 条，首跑建议 1")
    ap.add_argument("--dry-run", action="store_true", help="不发请求不花钱，只打印 payload 与账本预览")
    a = ap.parse_args()
    model = a.model or (BAILIAN_MODEL_DEFAULT if a.backend == "bailian" else COMFY_MODEL_DEFAULT)

    rows = read_prompts(Path(a.prompts))[: a.limit] if a.limit else read_prompts(Path(a.prompts))
    if not rows:
        sys.exit("prompts 文件为空或不存在：" + a.prompts)

    env = load_env()
    client = None
    api_key = ""
    base_url = env.get("DASHSCOPE_HTTP_BASE_URL", "") or BAILIAN_BASE_DEFAULT
    if not a.dry_run:
        if a.backend == "bailian":
            api_key = env.get("DASHSCOPE_API_KEY", "")
            if not api_key:
                sys.exit("缺 DASHSCOPE_API_KEY：百炼控制台创建 Key（华北2北京地域），写进同目录 .env。")
        else:
            api_key = env.get("COMFY_API_KEY", "")
            if not api_key:
                sys.exit("缺 COMFY_API_KEY：把 Key 写进同目录 .env（B3 那一步），或先用 --dry-run 看 payload。")
            try:
                from comfy_sdk import Comfy
            except ImportError:
                sys.exit('先装 SDK：E:\\anaconda3\\python.exe -m pip install "comfy-sdk>=0.3.0"')
            client = Comfy(api_key=api_key)

    out_dir = Path(OUT_DIR / a.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    for r in rows:
        shot, scale = r["镜号"].strip(), r["景别"].strip()
        seed = int(r["seed"])
        # 行内「尺寸」列优先，没有就用 --size 的全局值（D2 的横屏对照组靠这个）
        size = (r.get("尺寸") or "").strip() or a.size
        payload = build_payload(r["提示词"].strip(), (r.get("负向词") or "").strip(), seed, size, a.backend)
        print("\n=== %s | %s | seed=%d | size=%s | backend=%s ===" % (shot, scale, seed, size, a.backend))

        if a.dry_run:
            print("[dry-run] payload =", json.dumps(payload, ensure_ascii=False))
            print("[dry-run] 账本将写：模型=%s 档位=t2i 分辨率=%s 单价=%.2f 元/张（待实测）"
                  % (model, size.replace("_", "x"), a.price))
            continue

        # 文件名必须带分辨率：D2 宽高比实验里同镜号同 seed 会出多张，不带就会互相覆盖。
        # 存在性检查放在调用之前：重复跑同一条不会白烧钱，也不会出现「花了钱没记账」。
        dest = out_dir / ("%s_%s_%s_seed%d.png"
                          % (a.project, shot, size.replace("_", "x"), seed))
        if dest.exists():
            print("[skip] 已存在同名文件，跳过本条不请求：", dest)
            continue

        t0 = time.time()
        result, err = run_one(a.backend, client, api_key, model, payload, base_url)
        elapsed = round(time.time() - t0, 1)
        if err is not None:
            print("[fail]", explain_error(err, a.backend))
            append_ledger(project=a.project, shot=shot, scale=scale, seed=seed, duration=1,
                          price=a.price, model=model, tier="t2i",
                          res=size.replace("_", "x"), usable="否",
                          fail_reason=str(err)[:80], latency=elapsed, mode="api",
                          note="%s失败,%s,pv=%s" % (a.project, a.backend, r.get("提示词版本", "pv-v1")))
            continue

        url = extract_image_url(result)
        if not url:
            print("[fail] 返回里没有 image 字段（content 只带 text = 没产出资产）")
            append_ledger(project=a.project, shot=shot, scale=scale, seed=seed, duration=1,
                          price=a.price, model=model, tier="t2i",
                          res=size.replace("_", "x"), usable="否",
                          fail_reason="无image字段", latency=elapsed, mode="api",
                          note="%s失败,%s,pv=%s" % (a.project, a.backend, r.get("提示词版本", "pv-v1")))
            continue

        urllib.request.urlretrieve(url, dest)      # 链接 24h 有效，立刻落盘
        print("[ok] 已落盘：", dest, " 耗时 %.1fs" % elapsed)
        append_ledger(project=a.project, shot=shot, scale=scale, seed=seed, duration=1,
                      price=a.price, model=model, tier="t2i",
                      prompt_ver=(r.get("提示词版本") or "pv-v1"),
                      res=size.replace("_", "x"), usable="待判定",
                      latency=elapsed, mode="api",
                      note="%s,单价待D7实测,人工待复核" % a.backend)


if __name__ == "__main__":
    main()
