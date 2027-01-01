#!/usr/bin/env bash
# AWS CLI `credential_process`: trades a new GitHub OIDC token for AWS_ROLE_ARN
# credentials. The CLI re-runs it before they expire, so one command can outlast
# the role session.
set -euo pipefail

token=$(printf 'Authorization: bearer %s\n' "$ACTIONS_ID_TOKEN_REQUEST_TOKEN" |
  curl -fsS --header @- "$ACTIONS_ID_TOKEN_REQUEST_URL&audience=sts.amazonaws.com" |
  jq -er '.value | select(type == "string" and length > 0)')

printf '%s' "$token" | env -u AWS_PROFILE -u AWS_DEFAULT_PROFILE \
  AWS_CONFIG_FILE=/dev/null AWS_SHARED_CREDENTIALS_FILE=/dev/null \
  aws sts assume-role-with-web-identity \
  --no-sign-request \
  --role-arn "$AWS_ROLE_ARN" \
  --role-session-name GitHubActions \
  --web-identity-token file:///dev/stdin \
  --output json \
  --query '{Version: `1`, AccessKeyId: Credentials.AccessKeyId, SecretAccessKey: Credentials.SecretAccessKey, SessionToken: Credentials.SessionToken, Expiration: Credentials.Expiration}'
