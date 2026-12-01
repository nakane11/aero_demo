"""jax (XLA) の GPU の設定。jax を import する前に呼ぶ。"""
import os

# バッチ IK は小さなカーネルを反復 (while) のたびに大量に起動するので、反復の中身だけ
# でなく while・条件分岐も CUDA graph (command buffer) にまとめて起動を減らす。
# 既定の対象 (FUSION など) に WHILE と CONDITIONAL を足したもの。
COMMAND_BUFFER_FLAG = ('--xla_gpu_enable_command_buffer='
                       'FUSION,CUBLAS,CUBLASLT,CUSTOM_CALL,CUDNN,WHILE,CONDITIONAL')


def enable_while_command_buffer():
    """``XLA_FLAGS`` に ``COMMAND_BUFFER_FLAG`` を足す (既に command buffer の指定が
    あればそのまま)。"""
    flags = os.environ.get('XLA_FLAGS', '')
    if 'xla_gpu_enable_command_buffer' in flags:
        return
    os.environ['XLA_FLAGS'] = (flags + ' ' + COMMAND_BUFFER_FLAG).strip()
