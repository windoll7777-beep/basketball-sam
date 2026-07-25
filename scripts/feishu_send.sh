#!/usr/bin/env bash
# Hermes 飞书发图/文本。凭证 ~/.hermes/.env，HTTP/1.1 绕 sandbox HTTP/2 body 吞。
# 用法：
#   feishu_send.sh image <png路径> ["说明"]
#   feishu_send.sh text "消息内容"
set -uo pipefail
set -a; source ~/.hermes/.env 2>/dev/null; set +a
DOMAIN=https://open.feishu.cn
TYPE="${1:-}"; ARG="${2:-}"
CURL_RESOLVE=()
if [ -n "${FEISHU_RESOLVE_IP:-}" ]; then
  CURL_RESOLVE=(--resolve "open.feishu.cn:443:${FEISHU_RESOLVE_IP}")
fi

TOKEN=""
for _ in 1 2 3 4 5; do
  TOKEN=$(curl -4 -sS "${CURL_RESOLVE[@]+"${CURL_RESOLVE[@]}"}" --retry 4 --retry-all-errors --retry-delay 2 --tlsv1.2 --http1.1 -m 10 -X POST $DOMAIN/open-apis/auth/v3/tenant_access_token/internal \
    -H "Content-Type: application/json" \
    -d "{\"app_id\":\"$FEISHU_APP_ID\",\"app_secret\":\"$FEISHU_APP_SECRET\"}" \
    | python3 -c "import json,sys;print(json.load(sys.stdin).get('tenant_access_token',''))" 2>/dev/null)
  [ -n "$TOKEN" ] && break
  sleep 2
done
[ -z "$TOKEN" ] && { echo "no token" >&2; exit 1; }

if [ "$TYPE" = "image" ]; then
  [ ! -f "$ARG" ] && { echo "file not found: $ARG" >&2; exit 1; }
  # 飞书图片上限 5MB，超了缩到宽度 1600
  SIZE=$(stat -f%z "$ARG" 2>/dev/null || stat -c%s "$ARG" 2>/dev/null)
  SEND="$ARG"
  if [ "$SIZE" -gt 5000000 ]; then
    SEND="/tmp/_feishu_small.png"
    python3 -c "from PIL import Image; im=Image.open('$ARG'); w=1600; im.resize((w,int(im.height*w/im.width))).save('$SEND')"
    echo "resized -> $SEND ($(stat -f%z "$SEND" 2>/dev/null) bytes)" >&2
  fi
  RESP=$(curl -4 -sS "${CURL_RESOLVE[@]+"${CURL_RESOLVE[@]}"}" --retry 4 --retry-all-errors --retry-delay 2 --tlsv1.2 --http1.1 -m 30 -X POST "$DOMAIN/open-apis/im/v1/images" \
    -H "Authorization: Bearer $TOKEN" \
    -F "image_type=message" -F "image=@$SEND")
  IMG_KEY=$(echo "$RESP" | python3 -c "import json,sys;d=json.load(sys.stdin);print(d['data']['image_key'] if d.get('code')==0 else '')" 2>/dev/null)
  [ -z "$IMG_KEY" ] && { echo "upload failed: $RESP" >&2; exit 1; }
  CODE=$(curl -4 -sS "${CURL_RESOLVE[@]+"${CURL_RESOLVE[@]}"}" --tlsv1.2 --http1.1 -m 20 -X POST "$DOMAIN/open-apis/im/v1/messages?receive_id_type=chat_id" \
    -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
    -d "{\"receive_id\":\"$FEISHU_HOME_CHANNEL\",\"msg_type\":\"image\",\"content\":\"{\\\"image_key\\\":\\\"$IMG_KEY\\\"}\"}" \
    | python3 -c "import json,sys;d=json.load(sys.stdin);print(d.get('code',1))" 2>/dev/null)
  [ "${3:-}" != "" ] && curl -4 -sS "${CURL_RESOLVE[@]+"${CURL_RESOLVE[@]}"}" --tlsv1.2 --http1.1 -m 10 -X POST "$DOMAIN/open-apis/im/v1/messages?receive_id_type=chat_id" \
    -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
    -d "{\"receive_id\":\"$FEISHU_HOME_CHANNEL\",\"msg_type\":\"text\",\"content\":\"{\\\"text\\\":\\\"$3\\\"}\"}" >/dev/null
  echo "image sent (code=$CODE)"
  [ "$CODE" = "0" ] || exit 1
elif [ "$TYPE" = "video" ]; then
  [ ! -f "$ARG" ] && { echo "file not found: $ARG" >&2; exit 1; }
  # 缩到 < 25MB，640 宽
  SEND="$ARG"
  SIZE=$(stat -f%z "$ARG" 2>/dev/null || stat -c%s "$ARG" 2>/dev/null)
  if [ "$SIZE" -gt 24000000 ]; then
    SEND="/tmp/_feishu_small.mp4"
    ffmpeg -y -i "$ARG" -vf "scale=640:-2" -c:v libx264 -crf 28 -an "$SEND" >/dev/null 2>&1
  fi
  # 上传为 video file
  RESP=$(curl -4 -sS "${CURL_RESOLVE[@]+"${CURL_RESOLVE[@]}"}" --retry 4 --retry-all-errors --retry-delay 2 --tlsv1.2 --http1.1 -m 60 -X POST "$DOMAIN/open-apis/im/v1/files" \
    -H "Authorization: Bearer $TOKEN" \
    -F "file_type=mp4" -F "file_name=video.mp4" -F "file=@$SEND")
  FILE_KEY=$(echo "$RESP" | python3 -c "import json,sys;d=json.load(sys.stdin);print(d['data']['file_key'] if d.get('code')==0 else '')" 2>/dev/null)
  [ -z "$FILE_KEY" ] && { echo "upload failed: $RESP" >&2; exit 1; }
  # video 消息还必须带封面 image_key；仅 file_key 会被飞书拒绝。
  COVER="/tmp/_feishu_video_cover.jpg"
  ffmpeg -y -ss 0 -i "$SEND" -frames:v 1 -q:v 3 "$COVER" >/dev/null 2>&1
  [ -s "$COVER" ] || { echo "video cover generation failed" >&2; exit 1; }
  RESP=$(curl -4 -sS "${CURL_RESOLVE[@]+"${CURL_RESOLVE[@]}"}" --retry 4 --retry-all-errors --retry-delay 2 --tlsv1.2 --http1.1 -m 30 -X POST "$DOMAIN/open-apis/im/v1/images" \
    -H "Authorization: Bearer $TOKEN" \
    -F "image_type=message" -F "image=@$COVER")
  IMG_KEY=$(echo "$RESP" | python3 -c "import json,sys;d=json.load(sys.stdin);print(d['data']['image_key'] if d.get('code')==0 else '')" 2>/dev/null)
  [ -z "$IMG_KEY" ] && { echo "cover upload failed: $RESP" >&2; exit 1; }
  CODE=$(curl -4 -sS "${CURL_RESOLVE[@]+"${CURL_RESOLVE[@]}"}" --tlsv1.2 --http1.1 -m 20 -X POST "$DOMAIN/open-apis/im/v1/messages?receive_id_type=chat_id" \
    -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
    -d "{\"receive_id\":\"$FEISHU_HOME_CHANNEL\",\"msg_type\":\"media\",\"content\":\"{\\\"file_key\\\":\\\"$FILE_KEY\\\",\\\"image_key\\\":\\\"$IMG_KEY\\\"}\"}" \
    | python3 -c "import json,sys;d=json.load(sys.stdin);print(d.get('code',1))" 2>/dev/null)
  echo "video sent (code=$CODE) key=$FILE_KEY"
  [ "$CODE" = "0" ] || exit 1
elif [ "$TYPE" = "text" ]; then
  CODE=$(curl -4 -sS "${CURL_RESOLVE[@]+"${CURL_RESOLVE[@]}"}" --tlsv1.2 --http1.1 -m 10 -X POST "$DOMAIN/open-apis/im/v1/messages?receive_id_type=chat_id" \
    -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
    -d "{\"receive_id\":\"$FEISHU_HOME_CHANNEL\",\"msg_type\":\"text\",\"content\":\"{\\\"text\\\":\\\"$ARG\\\"}\"}" \
    | python3 -c "import json,sys;d=json.load(sys.stdin);print(d.get('code',1))" 2>/dev/null)
  echo "text sent (code=$CODE)"
  [ "$CODE" = "0" ] || exit 1
else
  echo "usage: $0 image <path> [note] | video <path> | text <msg>" >&2; exit 1
fi
