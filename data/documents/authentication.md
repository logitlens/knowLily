# Agent Gateway authentication

The Agent Gateway validates OAuth2 access tokens before processing incoming requests.

## What does a token check establish?

The gateway checks whether it can accept the credential presented with a request. A successful check lets the gateway proceed to the access decision. The sender still needs permission to contact the requested agent.

## Example request

Suppose a reporting agent sends a message to a billing agent. In a setup that uses bearer tokens, the request might include this HTTP header.

```http
Authorization: Bearer <access-token>
```

The placeholder represents the reporting agent's credential. The billing agent is the destination of the message.

## Troubleshooting a rejected token

- If the request lacks a credential, check whether the client attached the token to the outgoing request.
- If the token has expired, obtain a fresh token through the client's configured OAuth2 flow and retry.
- If a fresh token also fails, check whether the client requested a token for the intended service and environment.

When documenting a failure, record the request time, destination, and error message. Leave the token value out of the report.

## When to check permissions

If the gateway accepts the token but denies communication with a particular agent, review the sender and target entries described in [Agent Gateway authorization](authorization.md).
