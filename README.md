# 企业微信问答机器人

基于 FastAPI 的企业微信问答机器人，复用 LLM 网关 + RAG 知识库，支持基于 **MD 文档** 和 **源码项目（如 Java）** 回答问题。
企微接入支持三种形态：自建应用回调、智能机器人长连接、智能机器人 URL 回调。

> **知识库管理页面：启动服务后访问 `http://<地址>:8000/kb`**（根路径 `/` 也会自动跳转）。

---

## 一、快速开始

```bash
pip install -r requirements.txt
cp .env.example .env      # 填入企微凭证与 LLM 网关配置
uvicorn src.server:app --host 0.0.0.0 --port 8000
```

- 知识库管理页：`http://127.0.0.1:8000/kb`
- 健康检查：`GET /healthz`
- 企微自建应用回调：`GET/POST /wecom/callback`
- 智能机器人 URL 回调：`POST /aibot/callback`

---

## 二、MD 怎么上传？（3 种方式）

上传的本质 = 把文件切片写入向量库。机器人提问时先检索相关片段，再交给 LLM 生成**带引用来源**的答案；知识库无法回答时会明确说明并转人工。

### 方式 A：Web 页面上传（推荐）

打开 `http://<地址>:8000/kb`，在「① 上传文档 / 代码文件」区点击或拖拽上传 `.md`/`.txt`/`.java`/`.py`/`.go` 等文本文件，可多选，自动切片入库，页面实时显示结果。

### 方式 B：命令行索引整个目录

```bash
# 索引项目内 docs/ 及 knowledge/ 下的所有 md
python scripts/build_index.py

# 索引你自己的历史文档目录（递归）
python scripts/build_index.py D:/workflow/我的项目文档

# 清空后重建
python scripts/build_index.py --clear D:/workflow/我的项目文档
```

### 方式 C：上传项目压缩包（zip）

在 `/kb` 页面「② 上传 Java 项目（zip）」把整个项目打包上传，自动识别源码并建立索引。

上传的文件保存在 `KB_UPLOAD_DIR`（默认 `./data/uploads`），切片元数据在向量库中，页面「④ 已索引文件」支持单个删除与整体重建。

---

## 三、可以用 Redis 作为向量数据库吗？

**可以。** 项目已内置 `RedisVectorStore`，基于 Redis 的 RediSearch 向量字段（`VECTOR FLAT` + `COSINE` 距离），与默认 local 后端使用完全相同的向量算法，切换后端不改变业务代码。

### 前置条件

- 必须是 **Redis 8+ 官方镜像**（从 8.0 起内置 RediSearch 模块，`FT.*` 命令开箱即用）或 **Redis Stack**；普通 `redis:7` / `redis:alpine` 不带该模块，会报 `unknown command 'FT.CREATE'`。推荐 `redis:8`（library 官方镜像，体积小、国内加速器都能拉）。
- 安装客户端：`pip install redis`

### 切换步骤

1. `.env` 中设置：
   ```
   VECTOR_BACKEND=redis
   REDIS_URL=redis://localhost:6379/0
   REDIS_INDEX=wecom_kb_idx
   ```
2. 重启服务。首次使用会自动创建向量索引。
3. 打开 `/kb` 页面，右上角「向量库后端」显示 `redis`，即可用同样方式上传 MD / 索引项目。

> Docker 部署时 `docker-compose.yml` 默认使用 `redis:8`（内置向量模块、易拉取），并把 `REDIS_URL` 设成 `redis://redis:6379/0`。完整的 Redis + Docker 部署方案见下方「九、部署到虚拟机（Docker + Redis）」。

### 后端对比

| 后端 | 适用规模 | 需要做什么 | 特点 |
|---|---|---|---|
| `local`（默认） | 中小知识库，< 数万切片 | 无需安装 | 零依赖、SQLite 持久化、离线可用 |
| `redis` | 需要集中部署 / 多实例共享 | Redis Stack/8+ + `pip install redis` | 向量检索交给 Redis，多实例共享同一知识库 |
| `chroma` | 数千~数十万切片，追求语义质量 | `pip install chromadb` | 自带 embedding 模型，首次需下载 |
| `qdrant` | 企业级分布式/多租户 | 预留适配器 | 按 `RedisVectorStore` 同款实现即可 |

---

## 四、能读取本地 Java 项目来回答问题吗？

**可以。** 这是通过「索引源码」实现的：把项目文件（`.java`/`.py`/`.go`/`.xml`/`.properties`/`.md` 等）切片写入向量库，提问时检索相关代码片段作为参考，LLM 据此回答（例如“登录接口在哪实现？”“订单状态流转逻辑是什么？”）。

支持两种方式：

1. **页面上传 zip**：`/kb` 页面「② 上传 Java 项目（zip）」，无需服务访问本机路径。
2. **按路径索引**：`/kb` 页面「③ 按服务器路径索引」填入项目目录绝对路径，点「索引此项目」。仅识别文本源码，自动跳过 `.git`/`target`/`node_modules`/`build` 等目录与超大文件。

命令行也可：
```bash
python scripts/build_index.py --project D:/work/my-java-app
```

支持的扩展名在 `src/rag.py` 的 `CODE_EXTENSIONS` 中定义，可自行增删。默认跳过目录在 `DEFAULT_EXCLUDE_DIRS`。

---

## 五、Docker 部署到虚拟机后，还能上传 MD / 读取本地 Java 项目吗？

**能，但要注意「数据持久化」和「文件可见性」两件事。**

### 1）部署

```bash
# 编辑 .env 填入企微凭证和 LLM 配置后
docker compose up -d
# 访问 http://<虚拟机IP>:8000/kb
```

### 2）还能上传 MD 吗？—— 能，但必须挂载数据卷

上传的文件和向量库存放在容器内 `/app/data`。**如果不挂载卷，容器一旦重建数据就没了。** `docker-compose.yml` 已配置：

```yaml
volumes:
  - ./data:/app/data
```

这样数据落在虚拟机的 `./data` 目录，容器重建不丢失。上传方式不变（浏览器访问 `/kb` 页面上传）。

### 3）还能读取本地 Java 项目吗？—— 能，两种方式

- **方式一（推荐，无需挂载项目目录）**：把本地 Java 项目打成 zip，在 `/kb` 页面上传。文件进入容器后自动索引。
- **方式二（挂载卷）**：虚拟机上的 Java 项目目录用只读卷挂进容器，再在页面「按服务器路径索引」填**容器内路径**：

  ```yaml
  volumes:
    - /home/user/my-java-app:/app/projects/my-java-app:ro
  ```
  然后页面填 `/app/projects/my-java-app`。

  ⚠️ 注意：填的必须是**容器内的路径**（`/app/...`），不是你 Windows 本机或虚拟机上的原始路径；容器内看不到宿主路径，除非挂载进去。

### 简化原理

```
浏览器 --上传--> 容器 /kb API --> 写入 /app/data/uploads --> 切片 --> 向量库(/app/data 或 Redis)
                                                              |
企微提问 --> 检索向量库 --> 参考片段 + 问题 --> LLM --> 带引用的答案
```

---

## 六、企微接入方式

### 智能机器人 · 长连接（推荐，无需公网/备案）

后台拿到 **BotID + Secret** 后：

```bash
export AIBOT_BOT_ID=... AIBOT_BOT_SECRET=...
export LLM_GATEWAY_BASE_URL=... LLM_GATEWAY_API_KEY=... LLM_MODEL=...
python scripts/run_aibot.py
```
日志出现「✅ 智能机器人已连接并通过认证」即可在企微 @机器人提问。纯标准库实现，无需第三方 SDK。每个机器人同时只能有 1 条长连接。

### 智能机器人 · URL 回调

后台填 URL `https://你的域名/aibot/callback` 及 Token / EncodingAESKey，随服务启动自动生效（复用 `WECHAT_TOKEN` / `WECHAT_ENCODING_AES_KEY`）。

### 自建应用回调

```bash
export WECHAT_CORP_ID=... WECHAT_TOKEN=... WECHAT_ENCODING_AES_KEY=...
export WECHAT_AGENT_ID=... WECHAT_SECRET=...
uvicorn src.server:app --host 0.0.0.0 --port 8000
```

---

## 七、API 一览（知识库）

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/kb` | 知识库管理页面 |
| GET | `/kb/api/config` | 后端配置与统计（敏感信息脱敏） |
| GET | `/kb/api/files` | 已上传文件列表 |
| POST | `/kb/api/upload` | 上传 md/代码文件（multipart，字段 `files`） |
| POST | `/kb/api/upload-zip` | 上传项目 zip（字段 `file`） |
| POST | `/kb/api/index-path` | 按服务器路径索引项目 `{path, source}` |
| POST | `/kb/api/reindex` | 从上传目录重建全部索引 |
| DELETE | `/kb/api/files/{name}` | 删除文件及其索引切片 |
| POST | `/kb/api/search` | 检索测试 `{query, top_k}` |

---

## 八、二次开发

本项目是多 Agent 工作流的真实产物，源码已落盘为普通 Python 工程：

- 直接改 `src/` 下文件，重启即可生效；不在自动生成清单中的文件（如 `kb_admin.py`、`docker-compose.yml`）不会被「重新生成」覆盖。
- 可在工作台任务详情 →「真实项目文件」面板 →「用最新开发产物重新生成」，或用「人工介入 → 保留当前输出继续开发」让 Agent 增量迭代。
- 向量库、RAG、上传管理均为可二次开发模块（见 `src/vectorstore.py`、`src/rag.py`、`src/kb_admin.py`）。

## 九、部署到虚拟机（Docker + Redis 方案）

### 架构

```
宿主机（虚拟机）
├── redis   容器  redis:8（内置 RediSearch）→ 向量数据持久化到 ./redis-data（AOF）
├── web     容器  uvicorn :8000      → /kb 管理页 + URL 回调，端口 8000
└── bot     容器  run_aibot.py       → 企微长连接（无需公网 IP）
        三者共用 Redis（REDIS_URL=redis://redis:6379/0）
```

### 1）准备

把项目目录拷到虚拟机（无需拷 `.testvenv` / `data/kb.sqlite3` 这些大文件，索引可迁移或重建），保留 `src/ scripts/ requirements.txt Dockerfile docker-compose.yml .env .dockerignore`：

```bash
cd /opt/wecom-qa-bot          # 换成你的部署目录
# 编辑 .env：填 LLM 网关地址/密钥、企微 BotID/Secret，确认 AIBOT_MODE=longconn
vi .env
```

> `.env` 里 `VECTOR_BACKEND` 写 local 或 redis 都行——`docker-compose.yml` 的 `environment` 会强制覆盖为 `redis`。

**国内网络必做：配置镜像加速**（否则 `docker compose up` 拉镜像会 `i/o timeout`）：

```bash
sudo mkdir -p /etc/docker
sudo tee /etc/docker/daemon.json <<'EOF'
{
  "registry-mirrors": [
    "https://docker.xuanyuan.me",
    "https://docker.1ms.run",
    "https://docker.m.daocloud.io"
  ]
}
EOF
sudo systemctl daemon-reload
sudo systemctl restart docker
docker info | grep -A 5 "Registry Mirrors"   # 确认已生效
```

> 若加速源不稳定，可单独指定源拉取：`docker pull docker.xuanyuan.me/library/redis:8`（注意保留 `library/` 前缀），再 `docker tag` 成 `redis:8`。云主机优先用对应云厂商内网加速器（腾讯云 `mirror.ccs.tencentyun.com`、阿里云按账号生成的地址）。

### 2）首次启动

```bash
docker compose up -d --build     # 构建镜像并后台启动 redis + web + bot
docker compose ps                # 三个容器应均为 Up
docker compose logs -f bot       # 出现「智能机器人已连接并通过认证」即成功
```

访问 `http://<虚拟机IP>:8000/kb`，右上角「向量库后端」应显示 `redis`。

### 3）数据迁移（从 local 切到 Redis）

如果已有 Windows 本机索引好的 SQLite 库，不用在虚拟机重新索引 33 万切片，直接迁移：

```bash
# 把本机的 data/kb.sqlite3 拷到虚拟机，然后在宿主机执行（需 pip install redis）
python scripts/migrate_to_redis.py --sqlite ./data/kb.sqlite3 \
    --redis-url redis://127.0.0.1:6379/0 --clear

# 只想迁配置速查表和全量文档（更快）
python scripts/migrate_to_redis.py --source dumper-配置速查-KV对照表.md \
    --source dumper-8.2.1-全量配置说明.md --clear
```

> 若不想迁移，也可在 `/kb` 页面重新上传 MD / 索引 Git 仓库，redis 后端会自动建索引。

### 4）项目启动 / 停止 / 重启

```bash
docker compose up -d                # 启动全部（不重新构建）
docker compose up -d --build        # 改了源码/Dockerfile 后，重建并启动
docker compose stop                 # 停止容器（保留容器和数据）
docker compose start                # 再次启动
docker compose restart bot          # 只重启机器人容器
docker compose down                 # 停止并删除容器（redis-data 数据卷保留）
docker compose down -v              # 删除容器 AND 数据卷（清空 Redis 数据，慎用）
docker compose logs -f bot          # 实时看机器人日志
docker compose exec bot sh          # 进入机器人容器
```

### 5）更换容器内的某个 py 文件（三种方式）

**方式 A：临时改一下，立即生效（推荐调试用）**

```bash
# 从宿主机拷文件进容器（本地路径:容器路径）
docker cp ./src/rag.py wecom-qa-bot:/app/src/rag.py
docker cp ./src/aibot_service.py wecom-qa-bot:/app/src/aibot_service.py
docker compose restart bot          # 重启后加载新文件
```

**方式 B：改源码后重新构建（永久，推荐正式用）**

```bash
# 先改宿主机的 src/xxx.py，然后
docker compose up -d --build bot     # 只重建机器人镜像并重启
```

**方式 C：挂载源码目录（免重启，改完即生效）**

在 `docker-compose.yml` 里把这两行注释取消（web 和 bot 各一处）：

```yaml
    volumes:
      - ./src:/app/src               # 去掉行首的 # 
```

之后改宿主机 `src/xxx.py`，容器立即看到新代码（uvicorn 可热重载，bot 需 `docker compose restart bot`）：

```bash
docker compose restart web bot
```

> 验证容器内文件是否更新：`docker compose exec bot md5sum /app/src/rag.py`，与宿主机 `md5sum src/rag.py` 对比。

### 6）常见问题

- **`unknown command 'FT.CREATE'`**：用了不带向量模块的镜像，必须 `redis:8+`（内置）或 `redis/redis-stack`；`redis:7`/`alpine` 不行。
- **拉镜像超时**（`dial tcp ... i/o timeout`）：Docker Hub 国内不可达，配加速器（见下方准备步骤），或直接用 `redis:8`。
- **机器人连不上**：`.env` 里 `AIBOT_BOT_ID / AIBOT_BOT_SECRET` 是否正确，容器内 `docker compose logs bot` 看认证错误。
- **向量库后端显示 local**：确认 `docker-compose.yml` 的 `VECTOR_BACKEND: redis` 未被删，且容器已重启。
- **Redis 数据丢失**：`docker compose down` 不删数据；只有 `down -v` 才会清空 `./redis-data`。
- **`KeyError: 1`（aibot answer failed，紧跟 `vectorstore.py ... res[i + 1]`）**：redis-py 8.x / RESP3 下 `FT.SEARCH`、`FT.INFO` 返回的是 **bytes-key 的 dict**（不是旧的扁平 list），`vectorstore.py` 已升级为兼容解析（flat list / dict / Document 三种形态，字段在 `extra_attributes`，`count()` 也已兼容 dict）。遇到此错说明容器还在用旧文件，按第 5 节方式 A/B 重新同步 `src/vectorstore.py` 并重启。回归测试：`python scripts/test_vectorstore_redis_parse.py`（无需真实 Redis）。
  - **重要：为什么改好了又复现？** 如果只是 `docker cp` 把修复版拷进运行中的容器，代码**只在当前容器生效**；一旦执行 `docker compose up -d --force-recreate`（比如改 DNS、换配置）或 `down` 后重建，容器会从**旧镜像**启动，代码立刻回退到旧版，`KeyError: 1` 再次出现。彻底解决：`docker-compose.yml` 已给 web/bot 打开 `./src:/app/src` 挂载，改宿主机源码即生效、重建也不回退；若曾关闭该挂载，则改完源码后必须 `docker compose build bot web` 重新 build 镜像再重建。判断容器内是否修复版：`docker compose exec -T bot grep -c _parse_search_result /app/src/vectorstore.py`（应为 2）。
- **Redis 索引为空（检索无命中）**：向量数据需从本地 SQLite 迁移，`src/vectorstore.py` 修复后执行：
  `docker compose exec -T bot python scripts/migrate_to_redis.py --sqlite /app/data/kb.sqlite3 --redis-url redis://redis:6379/0 --clear --batch 2000`（33 万条约 2 分钟）。迁移完 `s.count()` 应等于 SQLite 切片数。
- **/kb 删除文件「没反应」**：向量库 33 万键时，旧 `delete_source` 逐条 `hget`（33 万次往返，实测 52s），前端一直等响应。已改为 pipeline 批量 + 子串粗筛（约 3-4s），并在页面加「正在删除，请稍候」进度提示。若仍偏慢，可给 hash 增加独立 `source` TAG 字段用 `FT.SEARCH` 精确定位（毫秒级，需重建索引）。
- **/kb 删除确认弹窗**：删除/删除仓库/重建索引的确认框已由浏览器原生 `confirm()` 改为页面内自定义 Modal（`/kb` 内嵌 HTML），支持 Esc/Enter/点遮罩关闭。
- **清空向量库重新上传**：`docker compose exec -T bot python -c "from src.vectorstore import RedisVectorStore; s=RedisVectorStore('redis://redis:6379/0','wecom_kb_idx'); s.clear(); print(s.count())"`。清空后切片数应为 0，再到 `/kb` 页面重新上传即可。
- **LLM 网关 `Name or service not known` / `[Errno -2]`（DNS 问题）**：`llm-gw.i2yun.com` 是**内网域名**，公共 DNS（8.8.8.8 / 223.5.5.5 / 114）查不到会返回 NXDOMAIN，这是正常的，**不要误判为域名失效**。只有内网 DNS `172.20.71.161` 能解析（→ 172.20.64.151）。宿主机 `/etc/resolv.conf` 改了没用——**Docker 容器创建时会缓存旧 DNS**，必须重建容器才生效。`docker-compose.yml` 已给 `web`/`bot` 显式加 `dns: [172.20.71.161, 114.114.114.114]`，改完后执行 `docker compose up -d --force-recreate --no-deps web bot`。验证：`docker compose exec -T bot cat /etc/resolv.conf`（应见 `ExtServers: [172.20.71.161 ...]`）、`docker compose exec -T bot python -c "import socket;print(socket.gethostbyname('llm-gw.i2yun.com'))"`（应输出 172.20.64.151）。
- **8版本/9版本配置区分**：`dumper-rdbms`（develop.learn）= 8版本，`iastream-parent`（feature/9.0）= 9版本，已分别克隆到 `data/projects/dumper-rdbms-8`、`data/projects/iastream-parent-9` 并注册到 `data/projects/repos.json`（`version` 字段填「8版本」「9版本」）。索引时 version 写入 metadata，回答时会标注配置属于哪个版本。通过 `/kb` 页面添加仓库时也有「版本标签」输入框。服务器克隆内网 Git 需把本地 `~/.ssh/id_rsa` 传到服务器 `~/.ssh/`（chmod 600）。当前索引约 24 万切片（8版 11.6万 + 9版 12.5万 + 速查表 613）。
- **回答不再显示「参考来源」**：已移除三处 `answer += "参考来源..."` 拼接，RAG prompt 也改为正向表述（只输出正文、不附来源清单）。同时 prompt 明确要求「只要检索到相关配置项就必须作答，禁止说未检索到/转人工」，修复了「文件里有配置却回复未检索到」的问题。相关回归测试：`python scripts/test_rag_version_prompt.py`、`python scripts/test_vectorstore_redis_parse.py`。
- **全量 reindex 返回 500 但数据已入库**：24 万切片批量写完后收尾统计时 Redis socket 写超时（`Timeout writing to socket`），数据其实已全部写入。`vectorstore.py` 已给 Redis 客户端加 `socket_timeout=60` 等参数，重启后 reindex 不再超时。
- **达梦 varchar 长度单位配置的版本归属（易错）**：`dm.varchar.length.in.char` **仅9版本（iastream-parent）存在**（`loader.properties`），**8版本（dumper-rdbms）源码中根本没有这个 key**（`git grep dm.varchar.length.in.char` 在8版为空）。8版本控制 varchar 长度单位/长度扩展的是 `data.type.mapper.varchar`（含 `lengthUnit` 字段），完整默认值 `{"multiFactor":4, "maxLength": 4000, "type0": "varchar2", "jdbcSqlType0": 12, "type1": "clob", "jdbcSqlType1":2005, "lengthUnit":"", "minLength": 4}`。绝不能把 `dm.varchar.length.in.char` 答成「8/9版本通用」。已修正三处：`rag.py` 的 `QUERY_SYNONYMS`（原来「达梦」「varchar长度单位」只映射到9版key，导致8版配置召不回）、`build_context` prompt（写入版本权威结论）、速查表 md 两个条目的版本标注。改完需重新索引速查表（重新上传同名 md 即可，会先删旧切片）并 `docker compose restart web bot`。验证问法：`达梦varchar varchar长度单位扩展`、`8版本 dumper-rdbms 达梦 varchar 长度单位怎么配`。

## 语义向量 RAG 升级（可选，提升检索精度）

默认 RAG 用 MD5 哈希向量（`text_vector()`），无语义能力，中文问法到英文配置 key 的映射全靠别名表 + FTS + token 重排兜底。可切换为 **bge-small-zh-v1.5 语义向量**（512 维，与现有索引 DIM 一致），大幅提升语义召回精度。

**为什么不用 LangChain**：精度由检索层算法决定，框架只是编排层。真正提升精度的是①语义 embedding ②rerank ③版本元数据过滤，这三点已在现有代码里实现，无需推倒重来。

**为什么不用网关 embedding**：内网网关 `llm-gw.i2yun.com` 只提供 10 个 chat 模型（kimi/Qwen/deepseek），`/v1/embeddings` 返回 `model_not_found`，没有 embedding 通道。改用本地 ONNX 模型。

**为什么不用 sentence-transformers/torch**：torch 依赖太重（国内源也要十几分钟），改用 `onnxruntime + tokenizers` 直接跑 bge 的 ONNX 模型（约 30MB 依赖 + 91MB 模型），CPU 加载仅 0.2s。

**模型文件准备**（境外 HF 不通、HF API 限流，需本地下载后上传）：
```bash
# 本地（能访问 hf-mirror 时）下载 bge ONNX 模型文件
BASE=https://hf-mirror.com/Qdrant/bge-small-zh-v1.5/resolve/main
for f in config.json tokenizer.json tokenizer_config.json special_tokens_map.json vocab.txt model_optimized.onnx; do
  curl -sL -o /tmp/bge-model/$f $BASE/$f
done
# 传到服务器并挂载进容器（docker-compose.yml 已配置 ./models:/app/models:ro）
scp /tmp/bge-model/* root@<服务器>:/opt/wecom-qa-bot/models/bge-small-zh-v1.5/
```

**开启步骤**：
1. 装轻量依赖（容器内，清华源）：`pip install onnxruntime tokenizers numpy -i https://pypi.tuna.tsinghua.edu.cn/simple/`
2. 用独立前缀重建语义索引（与旧 hash 索引隔离，可回滚）：
   `docker exec -d -e EMBEDDING_ENABLED=1 -e EMBEDDING_MODEL_PATH=/app/models/bge-small-zh-v1.5 wecom-qa-bot sh -c "cd /app && python scripts/rebuild_semantic_vectors.py --sqlite /app/data/kb.sqlite3 --redis-url redis://redis:6379/0 --index wecom_kb_idx_semantic --prefix sem: --batch 256 > /app/data/semantic_rebuild.log 2>&1"`
3. 验证检索效果后，把 `docker-compose.yml` 的 `REDIS_INDEX` 改为 `wecom_kb_idx_semantic`、`EMBEDDING_ENABLED` 改为 `1`，重启容器。
4. 回滚：把 `REDIS_INDEX` 改回 `wecom_kb_idx`、`EMBEDDING_ENABLED` 改回 `0`。两个索引共用同一批业务数据但 key 前缀不同（语义索引用 `sem:`），互不干扰。

**重要**：`scripts/rebuild_semantic_vectors.py` 有启动自检——模型未真正加载时会拒绝写入，防止把 hash 向量误当语义向量写进索引。查看进度用 `docker exec wecom-qa-bot tail -f /app/data/semantic_rebuild.log`。不要在服务器上用 `tail` 管道 + 短 SSH 超时反复诊断，会遗留僵尸 `docker exec` 进程拖垮负载。

**⚠️ 服务器过载止损（本次实测踩坑）**：这台虚拟机只有 2 核 CPU / 7.5G 内存，且同时跑着 info2soft 的 i2runner 业务系统（大量 PHP 定时任务）+ Redis（占 2.3G 内存）。全量重建 24 万条 ONNX 语义向量会把它彻底拖垮——表现为 SSH 卡在 banner、8000 端口无响应。遇到时：
1. 停止一切 SSH 诊断尝试（每次失败的连接会留一个 sshd 进程，加剧过载），耐心等 5-10 分钟让 OOM killer 或重建自身结束。
2. 能连上后先杀遗留进程：`ps aux | grep -E 'rebuild_semantic|docker compose exec' | grep -v grep`（逐个 kill -9），确认 `uptime` 的 load average 降到个位数。
3. 恢复服务：确认 `docker compose ps` 三个容器正常，`curl http://127.0.0.1:8000/kb` 能返回。
4. **建议**：这台服务器不要做全量 24 万条语义重建。更现实的做法是只语义化速查表（`--source dumper-配置速查-KV对照表.md`，613 条，几分钟完成），源码仍用 hash+FTS（代码里全是标识符，FTS 精确匹配本就够用）。配置问答是主要场景，速查表语义化即可满足。
5. 当前状态：`docker-compose.yml` 的 `EMBEDDING_ENABLED` 仍为 `0`，`REDIS_INDEX` 仍为旧索引 `wecom_kb_idx`，机器人保持原有 hash 向量方案正常工作——语义索引是独立前缀 `sem:`，切换失败不影响线上。

---

## 文档

- `docs/onboarding.md`：接入说明
- `docs/joint_test_report.md`：联调测试报告
