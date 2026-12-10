#!/bin/bash
# EC2 first-boot script (Amazon Linux 2023). Placeholders are filled by deploy.sh. NOT YET EXECUTED against a real account.
# The instance reads S3, ECR and the two SSM SecureString parameters through its IAM role; no secret is passed in user data.
set -euo pipefail
BUCKET="${BUCKET}"; REGION="${REGION}"; IMAGE="${IMAGE_URI}"; LOG_GROUP="${LOG_GROUP}"

dnf install -y docker            # AL2023 ships AWS CLI v2 preinstalled (unverified until a test boot)
systemctl enable --now docker
aws --version

mkdir -p /opt/commercerank/store
aws s3 sync "s3://${BUCKET}/serving/" /opt/commercerank/store/ --region "${REGION}" --only-show-errors
python3 -c 'import json,sys; sys.exit(0 if json.load(open("/opt/commercerank/store/meta.json")).get("key_scheme") == "hmac-sha256" else 1)'

# secrets -> an env file on tmpfs, readable by root only; never echoed
install -d -m 700 /run/commercerank
umask 077
{
  echo "COMMERCERANK_ID_KEY=$(aws ssm get-parameter --name /commercerank/id-key --with-decryption --query Parameter.Value --output text --region "${REGION}")"
  echo "COMMERCERANK_API_KEY=$(aws ssm get-parameter --name /commercerank/api-key --with-decryption --query Parameter.Value --output text --region "${REGION}")"
} > /run/commercerank/env

aws ecr get-login-password --region "${REGION}" | docker login --username AWS --password-stdin "${IMAGE%%/*}"
docker pull "${IMAGE}"
docker rm -f commercerank-api 2>/dev/null || true
docker run -d --name commercerank-api --restart unless-stopped \
  --read-only --tmpfs /tmp --cap-drop ALL --security-opt no-new-privileges:true \
  -p 8000:8000 -v /opt/commercerank/store:/app/store:ro \
  -e COMMERCERANK_MODE=full -e COMMERCERANK_ARTIFACTS=/app/store --env-file /run/commercerank/env \
  --log-driver=awslogs --log-opt awslogs-region="${REGION}" --log-opt awslogs-group="${LOG_GROUP}" \
  --log-opt awslogs-create-group=false \
  "${IMAGE}"
