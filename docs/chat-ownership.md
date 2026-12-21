# Chat ownership trust model

Chat requires a signed-in Better Auth session. Every history read, message,
approval and deletion checks the server-verified user ID against the chat's
owner. Knowing a chat ID alone is not enough to access or change a chat.
The browser generates new chat IDs with `crypto.randomUUID()` and stores them
per signed-in user in localStorage.

Anonymous chats created before sign-in was required remain in the database with
no owner, but cannot be read, continued, approved, deleted through the chat API,
or claimed by signing in. Users must start a new signed-in chat. This avoids
letting someone who knows an old chat ID claim its history.

This protects against chat-ID disclosure, not a stolen authenticated session,
malicious browser scripts or extensions acting as the user, a compromised
account or server, or access to the database and logs. Shared devices should
sign out. Protect authentication secrets and use HTTPS in production.
An authenticated user can also infer that a particular chat ID is already in
use by attempting to start a new chat with it; this does not reveal its history.
