# Put the demo online

The demo must stay online until judging ends, about April 30, 2027.

**What it needs:** any host with PHP 8.1 or newer and its `pdo_sqlite` and `gd` parts. Normal shared hosting has these. No build step, no Node, no Python.

1. Upload the `web` folder to a subfolder or subdomain.
2. Make sure the folder `swm-data` can be created two levels above `web/api/index.php`, outside the public folder. To choose another place, set `SWM_DATA`.
3. Open `/api/index.php`. It should answer `{"ok":true,"free":3,"test":true}`.
4. Make one pack on your phone and open its link on another phone.

Without PHP, the page still works on any static host, but a pack then stays on the phone that made it.

**MySQL instead of SQLite:** set `SWM_DSN`, `SWM_USER` and `SWM_PASS`.
