#!/usr/bin/env bash
# AWS CLI `credential_process`: trades a new GitHub OIDC token for AWS_ROLE_ARN
# credentials. The CLI re-runs it before they expire, so one command can outlast
# the role session.
set -euo pipefail

token=$(curl -fsS -H "Authorization: bearer $ACTIONS_ID_TOKEN_REQUEST_TOKEN" \
  "$ACTIONS_ID_TOKEN_REQUEST_URL&audience=sts.amazonaws.com" |
  sed -E 's/.*"value" *: *"([^"]+)".*/\1/')

AWS_CONFIG_FILE=/dev/null aws sts assume-role-with-web-identity \
  --role-arn "$AWS_ROLE_ARN" \
  --role-session-name GitHubActions \
  --web-identity-token "$token" \
  --output json \
  --query '{Version: `1`, AccessKeyId: Credentials.AccessKeyId, SecretAccessKey: Credentials.SecretAccessKey, SessionToken: Credentials.SessionToken, Expiration: Credentials.Expiration}'
