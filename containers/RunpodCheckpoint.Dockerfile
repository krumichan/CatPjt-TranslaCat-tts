FROM docker.io/runpod/queue-gpu@sha256:b821363939d5130857a47986047337ed35f17e844c2a3035cece947fc061dd6a AS acquire
COPY containers/fetch_qwen_checkpoint.py /tmp/fetch_qwen_checkpoint.py
RUN python /tmp/fetch_qwen_checkpoint.py

FROM docker.io/runpod/queue-gpu@sha256:b821363939d5130857a47986047337ed35f17e844c2a3035cece947fc061dd6a
COPY --from=acquire /checkpoint /opt/translacat/model-checkpoints/5d83992436eae1d760afd27aff78a71d676296fc
