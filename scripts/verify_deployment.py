"""Check a running deployment using only Python's standard library."""
import argparse
from datetime import datetime, timezone
from decimal import Decimal
import json
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen
import uuid


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--api", default="http://127.0.0.1:8010")
parser.add_argument("--ui", default="http://127.0.0.1:8510")
parser.add_argument("--live", action="store_true", help="Run real model calls; requires a configured server.")
parser.add_argument("--image", type=Path, help="Menu image for the live recognition request.")
parser.add_argument("--output", type=Path, default=Path("evidence/deployment_verification.json"))
args = parser.parse_args()
report = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "checks": [], "live_calls": args.live}


def request(method, url, payload=None, data=None, content_type=None, expected=200):
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode()
        headers["Content-Type"] = "application/json"
    if content_type:
        headers["Content-Type"] = content_type
    try:
        with urlopen(Request(url, data=data, method=method, headers=headers), timeout=240) as response:
            status, body = response.status, response.read()
    except HTTPError as error:
        status, body = error.code, error.read()
    report["checks"].append({"method": method, "url": url, "expected_status": expected, "actual_status": status})
    assert status == expected, f"{method} {url}: expected {expected}, received {status}"
    print(f"PASS {method} {url}: {status}", flush=True)
    try:
        return json.loads(body)
    except (ValueError, UnicodeDecodeError):
        return None


def upload(content, name="menu.png", expected=200):
    boundary = "menu-test-" + uuid.uuid4().hex
    body = (f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{name}"\r\n'
            'Content-Type: image/png\r\n\r\n').encode() + content + f"\r\n--{boundary}--\r\n".encode()
    return request("POST", args.api + "/recognize", data=body,
                   content_type=f"multipart/form-data; boundary={boundary}", expected=expected)


def save_result(name, value):
    path = args.output.parent / name
    path.write_text(json.dumps(value, ensure_ascii=True, indent=2) + "\n")


try:
    args.output.parent.mkdir(parents=True, exist_ok=True)
    health = request("GET", args.api + "/health")
    assert health["status"] == "ok"
    request("GET", args.ui + "/_stcore/health")
    request("GET", args.api + "/docs")
    spec = request("GET", args.api + "/openapi.json")
    assert {"/recognize", "/assist", "/menus"}.issubset(spec["paths"])
    summaries = request("GET", args.api + "/menus")
    assert len(summaries) == 22
    menu = request("GET", args.api + "/menus/10")
    assert len(menu["dishes"]) == 30
    request("GET", args.api + "/menus/unknown", expected=404)
    upload(b"not an image", expected=415)
    request("POST", args.api + "/assist", payload={"menu": menu, "target_language": "English",
            "preferences": {"budget": -1, "currency": "GBP"}}, expected=422)
    if args.live:
        assert args.image and args.image.is_file(), "--live needs --image pointing to a menu image."
        assert health["recognition_configured"] and health["translation_configured"], "Server AI configuration is missing."
        recognized = upload(args.image.read_bytes())
        assert recognized["dishes"], "Recognition returned no dishes."
        save_result("docker_recognition.json", recognized)
        assisted = request("POST", args.api + "/assist", payload={
            "menu": recognized, "target_language": "Spanish", "preferences": {}})
        assert len(assisted["dishes"]) == len(recognized["dishes"])
        for original, translated in zip(recognized["dishes"], assisted["dishes"]):
            assert all(original[key] == translated[key] for key in ("dish_name", "description", "price", "currency"))
            assert translated["translated_name"]
        ids = {dish["dish_id"] for dish in assisted["dishes"]}
        assert all(item["dish_id"] in ids for item in assisted["recommendations"])
        save_result("docker_assistance.json", assisted)
        budget = request("POST", args.api + "/assist", payload={"menu": menu,
            "target_language": "English", "preferences": {"budget": "3.30", "currency": "GBP"}})
        assert all(Decimal(item["price"]) <= Decimal("3.30") and item["currency"] == "GBP"
                   for item in budget["recommendations"])
        save_result("docker_budget.json", budget)
        report["recognized_dishes"] = len(recognized["dishes"])
        report["translated_dishes"] = len(assisted["dishes"])
        report["recommendations"] = len(assisted["recommendations"])
        report["budget_recommendations"] = len(budget["recommendations"])
    report["result"] = "passed"
except Exception as error:
    report["result"] = "failed"
    report["error_type"] = type(error).__name__
    raise
finally:
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
