# 便捷命令。Windows 无 make 时，直接参考下面注释中的等价 python 命令。
.PHONY: install ingest serve eval test reset docker-up help

help:
	@echo "make install   安装依赖"
	@echo "make ingest    建库（解析示例文档并写入双索引）"
	@echo "make serve     启动服务 http://localhost:8000"
	@echo "make eval      跑五组消融实验，生成评测报告"
	@echo "make test      运行单元测试"
	@echo "make reset     清空本地索引（.env 与源码不受影响）"

install:
	pip install -r requirements.txt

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

docker-up:
	docker compose up -d qdrant
