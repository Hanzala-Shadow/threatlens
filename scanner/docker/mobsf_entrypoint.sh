#!/bin/bash
set -euo pipefail
python3 manage.py migrate --noinput
python3 manage.py createsuperuser --noinput --email "" || true
python3 manage.py create_roles
exec gunicorn -b 0.0.0.0:8000 mobsf.MobSF.wsgi:application \
    --config=/opt/threatlens/mobsf_gunicorn.py --workers=1 --threads=1 \
    --timeout=190 --graceful-timeout=5 --backlog=16 \
    --worker-tmp-dir=/dev/shm --log-level=critical --log-file=- \
    --access-logfile=- --error-logfile=- --capture-output
