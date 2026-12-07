# Test Records

## Docker verification

- `deployment_verification.json`: HTTP results, fixture checks, and test environment.
- `docker_build.txt`: successful image build log.
- `docker_startup.txt`: healthy API and frontend startup.
- `docker_automated_tests.txt`: 30 passing tests inside the API container.
- `docker_http_checks.txt`: live API status codes.
- `docker_containers.json`: running service states and port mappings.
- `deployment_test_menu.png`: synthetic test menu, not a training dataset.
- `docker_recognition.json`, `docker_assistance.json`, `docker_budget.json`: actual endpoint responses.

Menu recognition returned four dishes with the expected names, prices and USD currency. The assistance endpoint translated them into Spanish. The sample-menu budget check kept recommendations within GBP 3.30.

## Earlier checks

`live_tests.json` summarizes earlier local results. `automated_tests.txt` contains the earlier local test summary. Docker verification above is a separate, later run.

No API key is included. Translation output retains its requested language. These tests check application behavior, not overall model accuracy.
