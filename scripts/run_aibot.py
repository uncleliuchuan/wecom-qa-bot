"""智能机器人长连接模式启动入口。

用法：
    # 方式一：环境变量
    AIBOT_BOT_ID=xxx AIBOT_BOT_SECRET=yyy python scripts/run_aibot.py

    # 方式二：写入 .env（推荐）
    AIBOT_MODE=longconn
    AIBOT_BOT_ID=xxx
    AIBOT_BOT_SECRET=yyy
    python scripts/run_aibot.py

说明：长连接由本进程主动连到 wss://openws.work.weixin.qq.com，
无需公网 IP / 域名 / 备案 / Nginx，也不需要 Token/EncodingAESKey。
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

# 允许从项目根目录直接运行
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import get_settings, setup_logging  # noqa: E402
from src.aibot_service import get_aibot_service  # noqa: E402
from src.aibot_ws import AibotWSClient, DEFAULT_WS_HOST  # noqa: E402


def main() -> None:
    settings = get_settings()
    setup_logging(settings)
    log = logging.getLogger("run_aibot")

    bot_id = os.getenv("AIBOT_BOT_ID") or settings.aibot_bot_id
    secret = os.getenv("AIBOT_BOT_SECRET") or settings.aibot_bot_secret
    if not bot_id or not secret:
        log.error(
            "缺少机器人凭证。请设置 AIBOT_BOT_ID 和 AIBOT_BOT_SECRET，"
            "或写入 .env 文件。可在企业微信管理后台→智能机器人→编辑→API模式获取。"
        )
        sys.exit(2)

    service = get_aibot_service()
    client = AibotWSClient(
        bot_id=bot_id,
        secret=secret,
        heartbeat_sec=settings.aibot_heartbeat_sec,
    )

    @client.on("authenticated")
    def on_auth(_frame):
        log.info("✅ 智能机器人已连接并通过认证，开始接收消息")

    @client.on("message.text")
    def on_text(frame):
        service.handle_frame(frame, client)

    # 图片 / 图文混排：与文本走同一处理入口，由 service 下载解密后交给视觉模型
    @client.on("message.image")
    def on_image(frame):
        log.info("收到图片消息，开始处理")
        service.handle_frame(frame, client)

    @client.on("message.mixed")
    def on_mixed(frame):
        log.info("收到图文混排消息，开始处理")
        service.handle_frame(frame, client)

    # 文件消息：下载解密后缓存，配合后续提问做内容分析（日志/堆栈/配置等）
    @client.on("message.file")
    def on_file(frame):
        log.info("收到文件消息，开始处理")
        service.handle_frame(frame, client)

    @client.on("event.enter_chat")
    def on_enter(frame):
        service.handle_enter_chat(frame, client)

    @client.on("disconnected")
    def on_disconnect(frame):
        log.warning("连接断开：%s", frame)

    @client.on("error")
    def on_error(frame):
        log.error("长连接错误：%s", frame)

    log.info("启动智能机器人长连接（bot_id=%s***，ws=%s）", str(bot_id)[:4], DEFAULT_WS_HOST)
    try:
        client.run_forever()
    except KeyboardInterrupt:
        log.info("已停止")
    finally:
        client.stop()


if __name__ == "__main__":
    main()
