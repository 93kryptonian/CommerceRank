#!/usr/bin/env bash
# CommerceRank AWS deployment helper (alternative path; Render is the primary target). DRY RUN BY DEFAULT: prints every AWS
# command and runs none. NOTHING HERE HAS BEEN EXECUTED AGAINST A REAL ACCOUNT.
#   deploy/aws/deploy.sh                 -> prints the plan
#   DRY_RUN=0 deploy/aws/deploy.sh all   -> executes (needs an AWS profile with admin-like rights for first setup, the owner's
#                                           approval, a clean git tree, TLS in front of the API and the two SSM secrets)
# Required environment: AWS_PROFILE (never an access key), BUCKET (globally unique), ALLOWED_CIDR (e.g. your office /32).
# Optional: STORE_DIR (default artifacts/serving_hmac_none), LOG_RETENTION_DAYS (default 30), TLS_TERMINATION (alb|caddy),
#           PUBLISHER_DEPLOYED=1 (only then are the CloudWatch metric alarms created; see step_alarms).
# Steps: bucket | role | logs | image | store | alarms | instance | all
# Secrets: the HMAC key and the API key live in SSM Parameter Store as SecureString (/commercerank/id-key, /commercerank/api-key),
# created by the owner (`aws ssm put-parameter --type SecureString ...`); this script never reads or prints them.
set -euo pipefail
: "${AWS_PROFILE:?set AWS_PROFILE to a named profile (SSO recommended); do not export long-lived keys}"
: "${BUCKET:?set BUCKET}"
: "${ALLOWED_CIDR:?set ALLOWED_CIDR to the network allowed to call the API, e.g. 203.0.113.7/32 (never 0.0.0.0/0)}"
REGION="${REGION:-ap-southeast-3}"           # Jakarta; confirm data-residency requirements with legal/compliance
INSTANCE_TYPE="${INSTANCE_TYPE:-t3.small}"
LOG_GROUP="/commercerank/api"
LOG_RETENTION_DAYS="${LOG_RETENTION_DAYS:-30}"
DRY_RUN="${DRY_RUN:-1}"
HERE="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(cd "$HERE/../.." && pwd)"
STORE_DIR="${STORE_DIR:-$ROOT/artifacts/serving_hmac_none}"

if [[ "$ALLOWED_CIDR" == "0.0.0.0/0" ]]; then echo "refusing: ALLOWED_CIDR must not be open to the internet"; exit 2; fi
run() { echo "+ $*"; [[ "$DRY_RUN" == "1" ]] || "$@"; }
# D3: immutable image tags from the git commit; never :latest. A real run refuses a dirty tree (the tag would lie).
GIT_SHA="$(git -C "$ROOT" rev-parse --short=12 HEAD)"
if [[ -n "$(git -C "$ROOT" status --porcelain --untracked-files=no)" ]]; then
  [[ "$DRY_RUN" == "1" ]] || { echo "refusing: uncommitted changes; commit first so the image tag names the code"; exit 2; }
  echo "(dry run: the working tree has uncommitted changes; a real run would refuse)"
fi
ACCOUNT_ID="$([[ "$DRY_RUN" == "1" ]] && echo 000000000000 || aws sts get-caller-identity --query Account --output text)"
IMAGE_URI="${ACCOUNT_ID}.dkr.ecr.${REGION}.amazonaws.com/commercerank-api:${GIT_SHA}"
render() { sed -e "s#\${BUCKET}#$BUCKET#g" -e "s#\${REGION}#$REGION#g" -e "s#\${ACCOUNT_ID}#$ACCOUNT_ID#g" -e "s#\${IMAGE_URI}#$IMAGE_URI#g" -e "s#\${LOG_GROUP}#$LOG_GROUP#g" "$1"; }

step_bucket() {
  run aws s3api create-bucket --bucket "$BUCKET" --region "$REGION" --create-bucket-configuration "LocationConstraint=$REGION"
  run aws s3api put-public-access-block --bucket "$BUCKET" --public-access-block-configuration BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true
  run aws s3api put-bucket-encryption --bucket "$BUCKET" --server-side-encryption-configuration '{"Rules":[{"ApplyServerSideEncryptionByDefault":{"SSEAlgorithm":"aws:kms"}}]}'
  run aws s3api put-bucket-versioning --bucket "$BUCKET" --versioning-configuration Status=Enabled
}
step_role() {
  render "$HERE/iam-ec2-policy.json" > "$HERE/.policy.rendered.json"
  run aws iam create-role --role-name commercerank-api --assume-role-policy-document '{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"ec2.amazonaws.com"},"Action":"sts:AssumeRole"}]}'
  run aws iam put-role-policy --role-name commercerank-api --policy-name commercerank-api --policy-document "file://$HERE/.policy.rendered.json"
  run aws iam create-instance-profile --instance-profile-name commercerank-api
  run aws iam add-role-to-instance-profile --instance-profile-name commercerank-api --role-name commercerank-api
}
step_logs() {  # D1: the container uses awslogs with create-group=false, so the group must exist before the first boot
  run aws logs create-log-group --log-group-name "$LOG_GROUP" --region "$REGION"
  run aws logs put-retention-policy --log-group-name "$LOG_GROUP" --retention-in-days "$LOG_RETENTION_DAYS" --region "$REGION"
}
step_image() {
  run aws ecr create-repository --repository-name commercerank-api --image-scanning-configuration scanOnPush=true --image-tag-mutability IMMUTABLE --region "$REGION"
  run bash -c "aws ecr get-login-password --region $REGION | docker login --username AWS --password-stdin ${IMAGE_URI%%/*}"
  run docker build -f "$ROOT/docker/api.Dockerfile" --build-arg "GIT_SHA=$GIT_SHA" -t "$IMAGE_URI" "$ROOT"
  run docker push "$IMAGE_URI"
}
step_store() {  # only an HMAC-keyed store may leave the machine; the deprecated raw-id stores are refused
  [[ -s "$STORE_DIR/meta.json" ]] || { echo "refusing: no store at $STORE_DIR (build it: make serving-store)"; exit 2; }
  python3 -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1])).get("key_scheme") == "hmac-sha256" else 1)' "$STORE_DIR/meta.json" \
    || { echo "refusing: $STORE_DIR is not an HMAC-keyed store (key_scheme hmac-sha256)"; exit 2; }
  run aws s3 sync "$STORE_DIR/" "s3://$BUCKET/serving/" --region "$REGION" --sse aws:kms --exclude "DEPRECATED.md" --delete
}
step_alarms() {  # D2: the metrics publisher does not run on the instance yet; without it every alarm would see no data
  if [[ "${PUBLISHER_DEPLOYED:-0}" != "1" ]]; then
    echo "skipping alarms: no metrics publisher runs on the instance (decision: alarms are created only together with a publisher; see docs/deployment.md)"
    return 0
  fi
  DRY_RUN="$DRY_RUN" REGION="$REGION" bash "$HERE/alarms.sh"   # alarms.sh has its own dry-run switch
}
step_instance() {  # D4: TLS is a precondition; the API itself speaks plain HTTP behind the terminator
  if [[ "$DRY_RUN" != "1" && -z "${TLS_TERMINATION:-}" ]]; then
    echo "refusing: set TLS_TERMINATION (alb or caddy) after putting TLS in front of port 8000; customer ids travel in request paths"; exit 2
  fi
  render "$HERE/user-data.sh" > "$HERE/.user-data.rendered.sh"
  run aws ec2 create-security-group --group-name commercerank-api --description "CommerceRank API" --region "$REGION"
  run aws ec2 authorize-security-group-ingress --group-name commercerank-api --protocol tcp --port 8000 --cidr "$ALLOWED_CIDR" --region "$REGION"
  run aws ec2 run-instances --region "$REGION" --instance-type "$INSTANCE_TYPE" --iam-instance-profile Name=commercerank-api \
    --image-id resolve:ssm:/aws/service/ami-amazon-linux-latest/al2023-ami-kernel-default-x86_64 --security-groups commercerank-api \
    --metadata-options HttpTokens=required,HttpEndpoint=enabled --block-device-mappings 'DeviceName=/dev/xvda,Ebs={VolumeSize=16,Encrypted=true}' \
    --user-data "file://$HERE/.user-data.rendered.sh" --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=commercerank-api},{Key=GitSha,Value=$GIT_SHA}]"
}

echo "image tag: commercerank-api:${GIT_SHA} (immutable, from the git commit)"
case "${1:-plan}" in
  bucket) step_bucket ;; role) step_role ;; logs) step_logs ;; image) step_image ;; store) step_store ;; alarms) step_alarms ;; instance) step_instance ;;
  all|plan) step_bucket; step_role; step_logs; step_image; step_store; step_alarms; step_instance ;;
  *) echo "unknown step"; exit 2 ;;
esac
[[ "$DRY_RUN" == "1" ]] && echo "(dry run: nothing was executed; set DRY_RUN=0 to apply)"
