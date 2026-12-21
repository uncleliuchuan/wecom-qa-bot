# 企业微信问答机器人接入说明

## 1. 环境要求

- Python 3.10+
- Docker（可选）
- 已部署且可访问的 LLM 网关
- 企业微信管理员权限

## 2. 配置清单

所有密钥与运行时参数均通过环境变量注入，禁止硬编码。

| 环境变量 | 来源 | 说明 |
|---|---|---|
| `WECHAT_CORP_ID` | configmap | 企业微信 CorpID |
| `WECHAT_TOKEN` | secret | 回调 Token |
| `WECHAT_ENCODING_AES_KEY` | secret | 43 字符 EncodingAESKey |
| `WECHAT_AGENT_ID` | configmap | 应用 AgentID |
| `WECHAT_SECRET` | secret | 应用 Secret（主动推送时使用） |
| `LLM_GATEWAY_BASE_URL` | configmap | LLM 网关地址 |
| `LLM_GATEWAY_API_KEY` | secret | LLM 网关 API Key |
| `LLM_MODEL` | configmap | 模型名称 |
| `SESSION_TTL` | env | 会话过期秒数，默认 600 |
| `SESSION_MAX_TURNS` | env | 最大保留轮数，默认 10 |
| `LOG_LEVEL` | env | 日志级别，默认 INFO |

## 3. 服务部署

### 3.1 构建镜像

```bash
docker build -t wecom-bot:latest .
```

### 3.2 运行容器

```bash
docker run -d -p 8000:8000 \
  -e WECHAT_CORP_ID=ww1234567890 \
  -e WECHAT_TOKEN=your_token \
  -e WECHAT_ENCODING_AES_KEY=your_aes_key \
  -e WECHAT_AGENT_ID=1000002 \
  -e WECHAT_SECRET=your_secret \
  -e LLM_GATEWAY_BASE_URL=https://gateway.example.com \
  -e LLM_GATEWAY_API_KEY=your_api_key \
  -e LLM_MODEL=gpt-4 \
  wecom-bot:latest
```

### 3.3 验证健康检查

```bash
curl https://<your-domain>/healthz
# 预期返回 {"status":"ok"}
```

## 4. 企业微信后台配置

1. 登录企业微信管理后台，进入「应用管理」创建自建应用。
2. 记录应用的 `AgentID` 与 `Secret`。
3. 在应用「接收消息」页面点击「设置 API 接收」。
4. 填写回调 URL：`https://<your-domain>/wecom/callback`。
5. 设置 `Token` 与 `EncodingAESKey`，并同步到服务环境变量。
6. 保存，等待提示「验证成功」。
7. 配置应用主页、可信域名与服务器出口 IP 白名单。

## 5. 功能验证

1. 在应用内发送文本消息，如「如何报销差旅费？」。
2. 观察服务日志，确认收到回调、解密成功、调用 LLM 网关、返回加密 XML。
3. 若 LLM 调用超过 4 秒，服务会返回 `success` 并通过主动推送下发回答。

## 6. 常见问题排查

| 问题 | 排查方向 |
|---|---|
| URL 验证失败 | 检查 `Token`、`EncodingAESKey`、`CorpID` 是否一致；确认服务可被公网访问 |
| 收到消息无回复 | 查看日志中 LLM 网关调用状态；检查 `MsgType` 是否为 `text` |
| 回调超时 | 启用主动推送，或缩短 LLM 调用超时时间 |
| 签名错误 | 校验 `msg_signature` 计算顺序与 SHA1 结果 |
| 主动推送失败 | 检查 `AgentID`、`Secret`、`CorpID` 是否正确；确认应用可见范围包含接收人 |

## 7. 安全注意

- 日志中不会输出 `Token`、`EncodingAESKey`、`Secret`、`API_KEY`。
- 密钥通过 secret/configmap 注入，禁止提交到代码仓库。
