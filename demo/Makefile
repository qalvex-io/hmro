.PHONY: up down build logs clean load

up:
	docker compose up -d

down:
	docker compose down

build:
	docker compose build

logs:
	docker compose logs -f

clean:
	docker compose down -v --rmi local

load:
	python loadgen/loadgen.py --spike --duration 120

load-light:
	python loadgen/loadgen.py --rps 5 --duration 60

load-heavy:
	python loadgen/loadgen.py --rps 100 --duration 60
