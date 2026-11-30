# JSON Web Tokens and API security

A JSON Web Token (JWT) is made of three parts: a header, a payload and a signature. The signature lets the server verify that the token was issued by a trusted party and was not modified.

Tokens should always carry an expiration time, set with the exp claim. With the HS256 algorithm, the signing secret must be long and random; a weak secret can be brute-forced offline. Never store sensitive data in the payload, because it is only base64-encoded, not encrypted.

Role-based access control (RBAC) assigns permissions to roles such as user or admin, then roles to users. Object-level authorization must also check that a user owns the resource they request, otherwise an attacker can read other users' data by changing an identifier.
