FROM python:3.12-slim
WORKDIR /review
RUN python -m pip install --no-cache-dir lark pandas loguru regex
COPY main.py ./
COPY flowagent/ flowagent/
COPY evaluation/ evaluation/
COPY scripts/ scripts/
COPY results/ results/
COPY data/samples/ data/samples/
ENTRYPOINT ["python","-B","main.py"]
CMD ["replay","--all"]
