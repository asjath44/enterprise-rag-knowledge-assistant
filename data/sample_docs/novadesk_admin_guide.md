# NovaDesk Admin Guide

> Synthetic sample document created for this portfolio project. "NovaDesk"
> is a fictional product and every limit below is invented for the demo.

## Single Sign-On Setup

NovaDesk supports SAML 2.0 single sign-on on the Enterprise plan. To enable single sign-on, an administrator uploads the identity provider metadata file under Settings, then Security, then SSO. After SSO is enforced, password login is disabled for all members except workspace owners. SCIM provisioning syncs users and groups every 60 minutes and deactivates accounts removed from the identity provider within 1 hour.

## Roles And Permissions

NovaDesk has four workspace roles: Owner, Admin, Member and Guest. Only Owners can change billing details or delete the workspace. Admins can invite members, manage integrations and view audit logs. Guests can access only the projects explicitly shared with them and cannot see the member directory. Role changes take effect immediately and are recorded in the audit log for 400 days.

## API Rate Limits

The NovaDesk API allows 600 requests per minute per workspace on the Growth plan and 3000 requests per minute on the Enterprise plan. Rate limit responses return HTTP status 429 with a Retry-After header. API tokens expire after 90 days unless an administrator sets a shorter lifetime. Webhook deliveries are retried 5 times with exponential backoff over 24 hours.

## Backups And Data Export

NovaDesk takes automated backups every 6 hours and retains them for 35 days. Workspace owners can export all workspace data as a ZIP archive from Settings, then Data, then Export. A full export is usually ready within 2 hours and the download link expires after 48 hours. Deleted projects enter a 30 day recycle bin before permanent deletion.

## Audit Logs

Audit logs record logins, permission changes, exports and deletions with the actor, timestamp and IP address. Audit logs are retained for 400 days on the Enterprise plan and 90 days on other plans. Admins can stream audit logs to a SIEM tool using the audit log API endpoint.
