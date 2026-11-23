# ============================================================
# 便捷命令。Windows 无 make 时，直接参考下方等价的 python 命令。
# ============================================================
.PHONY: install install-fastembed install-local ingest serve eval test reset doctor local-eval real-eval docker-up help

help:
	@echo "make install     安装基础依赖"
	@echo "make install-fastembed 安装轻量本地 Embedding（ONNX，约 90 MB 权重）"
	@echo "make install-local 安装其余可选依赖（Qdrant 等）"
	@echo "make ingest     建库（解析示例文档并写入双索引）"
	@echo "make serve      启动服务 http://localhost:8000"
	@echo "make eval       跑五组消融实验，生成评测报告"
	@echo "make test       运行单元测试"
	@echo "make reset      清空本地索引（.env 与源码不受影响）"
	@echo "make doctor     静态自检配置与索引维度（不加载模型）"
	@echo "make local-eval 本地真实 Embedding + 真实重排：重建索引并跑全套消融（零 API Key）"
	@echo "make real-eval  云 API 档：重建索引并跑全套评测（含生成，需 .env 密钥）"

install:
	pip install -r requirements.txt

install-fastembed:
	pip install "fastembed>=0.4,<1"

install-local:
	pip install -r requirements-optional.txt

ingest:
	python -m scripts.cli ingest --path data/sample

serve:
	python -m scripts.cli serve

eval:
	python -m scripts.cli evaluate --suite ablation

test:
	pytest tests -q

reset:
	python -m scripts.cli reset

doctor:
	python -m scripts.cli doctor

local-eval: doctor reset ingest
	python -m scripts.cli evaluate --suite all

real-eval: doctor reset ingest
	python -m scripts.cli evaluate --suite all --with-generation

docker-up:
	docker compose up -d qdrant
