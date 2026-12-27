# NovaTech Engineering & Security Handbook (2026)

## 1. Remote Work & Leave Policy
Full-time employees may work remotely up to 3 days per week. Core collaboration hours are 10:00 AM to 4:00 PM IST.
Employees receive 18 days of paid annual leave and 10 days of sick leave per calendar year. Unused annual leave up to 6 days rolls over into the next year; sick leave does not roll over.
Requests for leave longer than 5 consecutive business days must be submitted to your manager at least 14 days in advance via the HR portal.

## 2. Production Deployment Standards
All code changes to production microservices require at least two peer approvals on GitHub and a passing CI pipeline.
Direct pushes to the `main` branch are blocked. Every release must include an automated rollback script and a smoke test suite.
If error rate error code `ERR_504_GATEWAY` exceeds 1.5% for 5 consecutive minutes after deployment, the on-call engineer must trigger an immediate rollback via `deploy-ctl rollback --env prod`.

## 3. Security & Incident Response
Production API keys and database credentials must never be committed to Git repositories. All secrets are stored in HashiCorp Vault and rotated every 90 days.
Suspected security incidents must be reported to `secops@novatech.internal` within 30 minutes of discovery.
Laptops must have full-disk encryption enabled and automatic screen lock set to 5 minutes of inactivity.