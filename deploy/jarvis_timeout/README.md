# Jarvis timeouts without an always-on host

The scorer can use an [AWS Step Functions Standard wait](https://docs.aws.amazon.com/step-functions/latest/dg/state-wait.html)
and a short-lived AWS Lambda function for each automatic Jarvis rental. This
requires an AWS account. AWS services, including Secrets Manager, may incur charges.
No Linux host, inbound port, scheduled poller or credential on the GPU is required.

## Deploy once

1. In AWS Secrets Manager store the Jarvis API key for the scorer's account
   as a **plain text** secret, using the default managed key. Use the same
   region and account as the stack. Keep the value out of files, commands,
   shell history and deployment parameters. Protect this account-wide secret
   and limit access to the stack, function and execution role.
2. From this directory, with AWS SAM CLI, Docker and deployment credentials,
   set `JARVIS_SECRET_ARN` to the secret **ARN**. Review the change set before
   deployment. The container build packages the pinned Jarvis SDK for Lambda.

   ```bash
   sam validate --lint
   sam build --use-container
   sam deploy --stack-name parallax-jarvis-timeout --resolve-s3 --capabilities CAPABILITY_IAM --confirm-changeset --parameter-overrides "JarvisSecretArn=$JARVIS_SECRET_ARN"
   ```

3. Give the scorer's AWS CLI v2 identity only `states:StartExecution` on the
   output `GuardArn` and `states:GetExecutionHistory` on its executions.
   For the latter replace `:stateMachine:` in that ARN with `:execution:`
   and append `:frc-*`. The scorer needs no AWS access to the secret.
   The scorer's local Jarvis login is still used to create and release rentals.
4. Set `PARALLAX_JARVIS_GUARD_ARN` to `GuardArn` in the scorer process
   environment and restart it when idle. Use a synchronized system clock.
   An invalid ARN, missing AWS credentials, failed preflight or unconfirmed
   wait prevents provisioning. Unset the ARN to select the optional SSH guard.

## Lifecycle and limits

The scorer registers its random temporary key and starts one execution under
the same job name. Lambda verifies the key exists and the name is unused.
The scorer requires the latest event to show entry into the deadline wait
with matching job name, UTC deadline and a fresh preflight timestamp. It
never retries a create request if the provider response is lost.

The original deadline includes setup. Normal cleanup still runs immediately
on completion. Leave the managed execution in place even on early success.
At the deadline Lambda checks the exact name, pins the observed machine ID,
requests destruction, checks for disappearance and removes only the matching
temporary key. The workflow rechecks every five seconds during cleanup and
retries API errors with backoff. If the key remains but no instance has
appeared, it allows eight minutes for delayed provisioning. On return, use
the scorer's cleanup action to reconcile any local files and job status.

This protects new automatic Jarvis rentals only. Monitor failed and timed-out
executions and keep the stack, IAM permissions and secret available until
all rentals are confirmed gone. AWS or Jarvis outages, service limits and
provider release latency can extend billing past the requested deadline.
The timeout initiates cleanup and cannot guarantee a hard spending cap.

## Offline verification

From the repository root, run `python -m pytest -q tests/test_jarvis_aws.py tests/test_jarvis_guard.py`
with PyYAML installed and `cfn-lint -t deploy/jarvis_timeout/template.yaml`.
The tests simulate both sides of the handshake and cleanup without AWS or
Jarvis credentials. Deployment and live termination require separate verification.
