# tele_check.py
# -*- coding: utf-8 -*-
"""
Telegram chat_id 查詢與測試工具（直接填 TOKEN，不用 .env）

用法範例：
1. 查詢更新 (getUpdates)
   python tele_check.py updates

2. 查詢特定 @頻道 或 chat_id (getChat)
   python tele_check.py chat @你的頻道帳號

3. 傳送測試訊息
   python tele_check.py send <chat_id> "測試訊息"

4. 查看 bot 自身資訊
   python tele_check.py whoami
"""

import sys
import argparse
import requests

# 直接在這裡填你的 Token
TOKEN = "8370559785:AAGCFH-7AEJPcl6VvoA_ZzK0KYhhbvWzSpM"
API_BASE = f"https://api.telegram.org/bot{TOKEN}" if TOKEN else None


def _ensure_token():
    if not TOKEN:
        print(
            "❌ 未設定 TELEGRAM_BOT_TOKEN（請直接修改檔案內的 TOKEN 變數）",
            file=sys.stderr,
        )
        sys.exit(2)


def get_updates():
    _ensure_token()
    url = f"{API_BASE}/getUpdates"
    r = requests.get(url, timeout=15)
    r.raise_for_status()
    data = r.json()
    if not data.get("ok"):
        print("❌ getUpdates 失敗：", data, file=sys.stderr)
        sys.exit(1)
    results = data.get("result", [])
    if not results:
        print("（目前沒有新更新；請先在 Telegram 和 Bot 互動後再試）")
        return

    seen = set()

    def show_chat(chat, source):
        cid = chat.get("id")
        if cid in seen:
            return
        seen.add(cid)
        ctype = chat.get("type")
        title = chat.get("title") or chat.get("username") or "(no title)"
        print(
            f"✅ 來源={source:>14s}  chat_id={cid}  type={ctype}  title/username={title}"
        )

    for upd in results:
        if "message" in upd and "chat" in upd["message"]:
            show_chat(upd["message"]["chat"], "message")
        if "channel_post" in upd and "chat" in upd["channel_post"]:
            show_chat(upd["channel_post"]["chat"], "channel_post")
        if "my_chat_member" in upd and "chat" in upd["my_chat_member"]:
            show_chat(upd["my_chat_member"]["chat"], "my_chat_member")


def get_chat(chat_id_or_username: str):
    _ensure_token()
    url = f"{API_BASE}/getChat"
    r = requests.get(url, params={"chat_id": chat_id_or_username}, timeout=15)
    r.raise_for_status()
    data = r.json()
    if not data.get("ok"):
        print("❌ getChat 失敗：", data, file=sys.stderr)
        sys.exit(1)
    res = data["result"]
    cid = res.get("id")
    ctype = res.get("type")
    title = res.get("title") or res.get("username")
    print(f"✅ getChat 成功  chat_id={cid}  type={ctype}  title/username={title}")
    print(res)


def send(chat_id: str, text: str):
    _ensure_token()
    url = f"{API_BASE}/sendMessage"
    data = {"chat_id": chat_id, "text": text}
    r = requests.post(url, data=data, timeout=15)
    r.raise_for_status()
    resp = r.json()
    if not resp.get("ok"):
        print("❌ sendMessage 失敗：", resp, file=sys.stderr)
        sys.exit(1)
    print("✅ 已發送")


def whoami():
    _ensure_token()
    url = f"{API_BASE}/getMe"
    r = requests.get(url, timeout=10)
    r.raise_for_status()
    data = r.json()
    print(data)


def main():
    p = argparse.ArgumentParser(description="Telegram chat_id 查詢與測試")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("updates", help="從 getUpdates 中列出所有 chat_id")
    sp = sub.add_parser("chat", help="透過 getChat 查詢 @username 或數字ID")
    sp.add_argument("target")

    sp2 = sub.add_parser("send", help="發送測試訊息")
    sp2.add_argument("chat_id")
    sp2.add_argument("text")

    sub.add_parser("whoami", help="查看 Bot 資訊")

    args = p.parse_args()
    if args.cmd == "updates":
        get_updates()
    elif args.cmd == "chat":
        get_chat(args.target)
    elif args.cmd == "send":
        send(args.chat_id, args.text)
    elif args.cmd == "whoami":
        whoami()


if __name__ == "__main__":
    main()
