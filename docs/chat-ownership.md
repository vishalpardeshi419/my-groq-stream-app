# Chat ownership trust model

The browser generates new chat IDs with `crypto.randomUUID()` and stores them in
localStorage. The API accepts a valid UUID supplied by the client; it does not
verify that the client generated it.

Signed-in chats are scoped by the server-verified user ID. Anonymous chats use
`user_id = NULL`, so possession of the chat ID is effectively the credential:
another anonymous caller who knows it can read, continue, or delete that chat.
Pending approval IDs are returned with the chat and can also be used to submit
approval decisions. Document retrieval still requires sign-in.

The ID may leak through browser storage, scripts, extensions, shared devices,
request URLs, or logs. Randomness reduces guessing risk but does not protect a
leaked ID.

A small next step is to issue an authenticated, HttpOnly, Secure, SameSite
session cookie and bind anonymous chats to that session server-side, checking
the binding on reads, messages, deletion, and approvals. This is a proposal,
not the current behavior.
