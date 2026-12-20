# Engineering Onboarding and Incident Runbook

> Synthetic sample document created for this portfolio project. The company
> "Northwind Labs" and every process below are fictional.

## First Week Setup

New engineers receive a laptop, repository access and a buddy on day one. Development environments run in containers, and the setup script completes in about 20 minutes. Every new engineer ships a small production change in the first week with their buddy reviewing. Access to production databases is read-only by default and requires a ticket for write access.

## Code Review Standards

Every change needs at least one approving review, and changes to billing or authentication code need two approvals including a code owner. Reviewers respond within 1 business day. Pull requests larger than 400 lines should be split unless they are generated code or migrations. Continuous integration must pass, including unit tests and the linter, before merging to the main branch.

## Deployment Process

Services deploy through a canary release that sends 5 percent of traffic to the new version for 30 minutes. Automatic rollback triggers when the error rate rises above 2 percent or p95 latency rises above 800 milliseconds. Production deploys are frozen during the last week of December except for critical fixes approved by the engineering director.

## On-Call And Incidents

On-call rotations last 1 week and engineers receive a day off after a week with more than 3 night pages. The on-call engineer acknowledges a critical page within 10 minutes. Incident commanders run a blameless post-incident review within 5 business days, and action items are tracked to completion in the engineering backlog. Status page updates are posted for any incident affecting customers for more than 30 minutes.

## Working With AI Tools

Engineers may use AI coding assistants for boilerplate, tests and documentation drafts. Customer data and secrets must never be pasted into external AI tools. AI-generated code is reviewed to the same standard as human-written code, and the author remains responsible for correctness and licensing.
