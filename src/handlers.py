import time
import xml.etree.ElementTree as ET


def cdata(value: str) -> str:
    """构造 CDATA 段，并处理内容中可能出现的 ]]> 边界符。"""
    safe = value.replace("]]>", "]]]]><![CDATA[>")
    return f"<![CDATA[{safe}]]>"


def parse_incoming_message(xml_text: str) -> dict:
    """解析企业微信推送的明文 XML 消息。"""
    root = ET.fromstring(xml_text.encode("utf-8"))
    fields = [
        "ToUserName",
        "FromUserName",
        "CreateTime",
        "MsgType",
        "Content",
        "MsgId",
        "AgentID",
    ]
    result = {}
    for tag in fields:
        elem = root.find(tag)
        result[tag] = elem.text if elem is not None else ""
    return result


def build_text_message(to_user: str, from_user: str, content: str) -> str:
    """构造被动回复的企微文本消息 XML（未加密）。"""
    timestamp = str(int(time.time()))
    return (
        "<xml>"
        f"<ToUserName>{cdata(to_user)}</ToUserName>"
        f"<FromUserName>{cdata(from_user)}</FromUserName>"
        f"<CreateTime>{cdata(timestamp)}</CreateTime>"
        f"<MsgType>{cdata('text')}</MsgType>"
        f"<Content>{cdata(content)}</Content>"
        "</xml>"
    )


def build_response_xml(encrypted: str, msg_signature: str, timestamp: str, nonce: str) -> str:
    """构造带签名的企微加密响应 XML。"""
    return (
        "<xml>"
        f"<Encrypt>{cdata(encrypted)}</Encrypt>"
        f"<MsgSignature>{cdata(msg_signature)}</MsgSignature>"
        f"<TimeStamp>{cdata(timestamp)}</TimeStamp>"
        f"<Nonce>{cdata(nonce)}</Nonce>"
        "</xml>"
    )
