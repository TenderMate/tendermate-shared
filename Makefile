.PHONY: proto lint format install install-dev

# Regenerate gRPC stubs from proto/*.proto (SearchService, ApplyService).
# Requires dev deps: uv sync --group dev (or pip install "betterproto[compiler]>=2.0.0b7" grpcio-tools)
proto:
	mkdir -p src/grpc
	uv run python -m grpc_tools.protoc \
		-I proto \
		--python_betterproto_out=src/grpc \
		search_service.proto apply_service.proto

install:
	uv sync

install-dev:
	uv sync --group dev

lint:
	uv run ruff check src/

format:
	uv run ruff format src/
