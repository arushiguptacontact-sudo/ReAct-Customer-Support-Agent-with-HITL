# Source before running HyperFrames: uses the Node and ffmpeg installed in this folder.
V="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
export PATH="$V/node_modules/.bin:$V/node_modules/ffmpeg-static:$V/node_modules/ffprobe-static/bin/darwin/arm64:$PATH"
export HYPERFRAMES_FFMPEG_PATH="$V/node_modules/ffmpeg-static/ffmpeg"
export HYPERFRAMES_FFPROBE_PATH="$V/node_modules/ffprobe-static/bin/darwin/arm64/ffprobe"
export HYPERFRAMES_NO_TELEMETRY=1 HYPERFRAMES_NO_UPDATE_CHECK=1 HYPERFRAMES_SKIP_SKILLS=1
