# Where your prompt goes

The engine generates replies on your computer. What else can see the prompt depends on how you run it.

## Terminal

The CLI reads the model and your input locally. Its Blood package omits the `.Net` capability. On macOS and Linux, the [seal check](https://github.com/Heman10x-NGU/llama.blood/blob/main/tests/check_seal.sh) scans imports for known networking functions and checks linked libraries. It found zero network symbols in the CLI. On Windows, `dumpbin /imports blood_cpp.exe` shows four Winsock imports with Blood 0.0.28: `closesocket`, `ioctlsocket`, `setsockopt` and `WSAGetLastError` (ordinals 3, 10, 21 and 111). A minimal Blood program has the same four. The CLI has no direct imports for creating sockets, connecting, sending or receiving.

The CLI can start other processes, and Blood’s capability checks don’t cover native bridge code. Use operating system controls if you need to block network traffic.

## Local server

The server listens on `127.0.0.1` and accepts any API key. Other local programs can send requests. Only add a browser origin with `--allow-origin` if you trust that site.

The server doesn’t log prompts. If you enable the [SSD cache](./server.html#save-the-prompt-cache), it saves values that can reveal prompt contents. Use a private directory. Stop the server and delete that directory to clear the cache.

## Downloads and clients

Cloning the repository, fetching packages, and downloading models contact external services. A client or tool can send data elsewhere under its own settings. Check those settings before passing it private files.

## This website

The site serves its own fonts, sets no cookies, and uses no analytics. [GitHub Pages](https://docs.github.com/en/pages/getting-started-with-github-pages/what-is-github-pages#data-collection) logs visitors’ IP addresses for security, even if they haven’t signed in. Other sites have their own privacy policies when you follow a link.
