<?php
/**
 * Stick With Me: a small server for sticker packs and test gifts.
 * One file, PHP 8.1+, no framework. SQLite by default, MySQL if SWM_DSN is set.
 * Only finished stickers are stored. The photos stay on the rescuer's phone.
 */
declare(strict_types=1);

const FREE = 3;                 // stickers anyone can save
const MIN_RM = 3; const MAX_RM = 500;
const PACKS_A_DAY = 10; const GIFTS_A_DAY = 20;   // for one visitor
const MAX_FILE = 500 * 1024;    // chat apps refuse bigger stickers
const PLATFORM = 0.15;          // share for running PetFinder.my. The same number is in js/money.js

$HOME_DIR = getenv('SWM_DATA') ?: dirname(__DIR__, 2) . '/swm-data';   // outside the public folder

function out(array $d, int $code = 200): never {
    http_response_code($code);
    header('Content-Type: application/json; charset=utf-8'); header('Cache-Control: no-store'); header('X-Content-Type-Options: nosniff');
    echo json_encode($d, JSON_UNESCAPED_UNICODE | JSON_UNESCAPED_SLASHES); exit;
}
function fail(string $m, int $code = 400): never { out(['error' => $m], $code); }
function id(int $n = 10): string { $a = 'abcdefghjkmnpqrstuvwxyz23456789'; $s = ''; for ($i = 0; $i < $n; $i++) $s .= $a[random_int(0, strlen($a) - 1)]; return $s; }
function clean(mixed $v, int $max): string { $s = trim(preg_replace('/[\p{C}<>]+/u', ' ', is_string($v) ? $v : '') ?? ''); return mb_substr($s, 0, $max); }

function db(string $home): PDO {
    static $db; if ($db) return $db;
    if (!is_dir($home) && !mkdir($home, 0770, true)) fail('The server has no place to save packs.', 500);
    $dsn = getenv('SWM_DSN') ?: "sqlite:$home/swm.sqlite";
    $db = new PDO($dsn, getenv('SWM_USER') ?: null, getenv('SWM_PASS') ?: null, [PDO::ATTR_ERRMODE => PDO::ERRMODE_EXCEPTION, PDO::ATTR_DEFAULT_FETCH_MODE => PDO::FETCH_ASSOC, PDO::ATTR_EMULATE_PREPARES => false]);
    if (str_starts_with($dsn, 'sqlite')) $db->exec('PRAGMA journal_mode=WAL; PRAGMA busy_timeout=4000; PRAGMA foreign_keys=ON');
    $db->exec('CREATE TABLE IF NOT EXISTS packs (id VARCHAR(16) PRIMARY KEY, pet VARCHAR(40) NOT NULL, rescuer VARCHAR(60) NOT NULL, stickers TEXT NOT NULL, owner CHAR(64) NOT NULL, reports INT NOT NULL DEFAULT 0, made INT NOT NULL)');
    $db->exec('CREATE TABLE IF NOT EXISTS gifts (id VARCHAR(16) PRIMARY KEY, pack VARCHAR(16) NOT NULL, sen INT NOT NULL, fee INT NOT NULL, site INT NOT NULL, rescuer INT NOT NULL, way VARCHAR(10) NOT NULL, state VARCHAR(10) NOT NULL, token CHAR(64) NOT NULL, made INT NOT NULL)');
    $db->exec('CREATE TABLE IF NOT EXISTS visits (who CHAR(64) NOT NULL, what VARCHAR(12) NOT NULL, day CHAR(10) NOT NULL, n INT NOT NULL, PRIMARY KEY (who, what, day))');
    return $db;
}
function secret(string $home): string {
    $f = "$home/secret.key"; if (!is_file($f)) { file_put_contents($f, bin2hex(random_bytes(32)), LOCK_EX); chmod($f, 0600); }
    return trim((string) file_get_contents($f));
}
/** Count one action of this visitor today. The address is hashed with the day, so nobody can be followed. */
function limit(PDO $db, string $key, string $what, int $max): void {
    $day = gmdate('Y-m-d'); $who = hash_hmac('sha256', ($_SERVER['REMOTE_ADDR'] ?? '') . $day, $key);
    $q = $db->prepare('SELECT n FROM visits WHERE who=? AND what=? AND day=?'); $q->execute([$who, $what, $day]); $n = $q->fetchColumn();
    if ($n !== false && (int) $n >= $max) fail('That is enough for today. Please come back tomorrow.', 429);
    $db->prepare($n === false ? 'INSERT INTO visits (n, who, what, day) VALUES (1, ?, ?, ?)' : 'UPDATE visits SET n = n + 1 WHERE who=? AND what=? AND day=?')->execute([$who, $what, $day]);
    if (random_int(1, 50) === 1) $db->prepare('DELETE FROM visits WHERE day < ?')->execute([gmdate('Y-m-d', time() - 172800)]);
}
/** The same sum as js/money.js. The server's answer is the one that counts. */
function split_money(int $sen, string $way): array {
    $fee = match ($way) { 'qr' => .01 * $sen, 'wallet' => .014 * $sen, 'fpx' => 100, default => fail('Choose a way to pay.') };
    $fee = max(1, (int) round($fee)); $left = $sen - $fee; $site = (int) round($left * PLATFORM);
    return ['total' => $sen, 'fee' => $fee, 'site' => $site, 'rescuer' => $left - $site];
}
/** Accept a file only if it really is a 512×512 WebP that chat apps can use. */
function webp(string $b64): string {
    $b = base64_decode($b64, true); if ($b === false || strlen($b) < 30) fail('A sticker file is broken.');
    if (strlen($b) > MAX_FILE) fail('A sticker is bigger than 500 KB.', 413);
    if (substr($b, 0, 4) !== 'RIFF' || substr($b, 8, 4) !== 'WEBP' || unpack('V', substr($b, 4, 4))[1] + 8 !== strlen($b)) fail('Stickers must be WebP files.');
    $i = @getimagesizefromstring($b); if (!$i || $i[0] !== 512 || $i[1] !== 512) fail('Stickers must be 512 by 512.');
    return $b;
}
function pack_row(PDO $db, string $id): array { $q = $db->prepare('SELECT * FROM packs WHERE id=? AND reports < 3'); $q->execute([$id]); return $q->fetch() ?: fail('This pack was not found.', 404); }
function raised(PDO $db, string $id): array { $q = $db->prepare("SELECT COUNT(*) n, COALESCE(SUM(rescuer),0) sen FROM gifts WHERE pack=? AND state='paid'"); $q->execute([$id]); $r = $q->fetch(); return ['gifts' => (int) $r['n'], 'rescuer' => (int) $r['sen']]; }
/** A gift opens the pack only with its own token. */
function opened(PDO $db, string $pack): bool {
    $g = (string) ($_GET['g'] ?? ''); $t = (string) ($_GET['t'] ?? ''); if (!$g || !$t) return false;
    $q = $db->prepare("SELECT token FROM gifts WHERE id=? AND pack=? AND state='paid'"); $q->execute([$g, $pack]); $h = $q->fetchColumn(); return $h && hash_equals($h, hash('sha256', $t));
}
function view(PDO $db, array $p, bool $open): array {
    $s = json_decode($p['stickers'], true); $auth = $open ? '&g=' . rawurlencode((string) $_GET['g']) . '&t=' . rawurlencode((string) $_GET['t']) : '';
    foreach ($s as $i => &$x) $x = ['name' => $x['name'], 'words' => $x['words'], 'moves' => $x['moves'], 'open' => $open || $i < FREE, 'url' => "api/index.php?do=file&id={$p['id']}&n=$i$auth"];
    return ['id' => $p['id'], 'pet' => $p['pet'], 'rescuer' => $p['rescuer'], 'at' => (int) $p['made'] * 1000, 'stickers' => $s, 'raised' => raised($db, $p['id'])];
}

$do = (string) ($_GET['do'] ?? 'hello'); $id = preg_replace('/[^a-z0-9]/', '', (string) ($_GET['id'] ?? '')); $post = $_SERVER['REQUEST_METHOD'] === 'POST'; $in = [];
if ($post) {
    if ((int) ($_SERVER['CONTENT_LENGTH'] ?? 0) > 16 * 1024 * 1024) fail('This pack is too big. Use fewer moving stickers.', 413);
    if (!str_starts_with($_SERVER['CONTENT_TYPE'] ?? '', 'application/json')) fail('Send JSON.', 415);   // also stops forms on other sites
    $in = json_decode((string) file_get_contents('php://input'), true); if (!is_array($in)) fail('The message could not be read.');
}
try {
    if ($do === 'hello') out(['ok' => true, 'free' => FREE, 'test' => true]);
    $db = db($HOME_DIR); $key = secret($HOME_DIR);

    if ($do === 'make' && $post) {
        $pet = clean($in['pet'] ?? '', 24); if ($pet === '') fail("Add the pet's name first."); $s = $in['stickers'] ?? null; if (!is_array($s) || count($s) < 1 || count($s) > 30) fail('A pack has 1 to 30 stickers.');
        $files = []; $meta = []; foreach (array_values($s) as $i => $x) { $files[] = webp((string) ($x['data'] ?? '')); $meta[] = ['name' => sprintf('%02d-', $i + 1) . (preg_replace('/[^a-z0-9-]+/', '', strtolower(substr((string) ($x['slug'] ?? ''), 0, 30))) ?: 'sticker') . '.webp', 'words' => clean($x['words'] ?? '', 28), 'moves' => !empty($x['moves'])]; }
        limit($db, $key, 'pack', PACKS_A_DAY); $new = id(); $dir = "$HOME_DIR/packs/$new"; if (!mkdir($dir, 0770, true)) fail('The pack could not be saved.', 500);
        foreach ($files as $i => $b) if (file_put_contents("$dir/$i.webp", $b) !== strlen($b)) fail('The pack could not be saved.', 500);
        $owner = bin2hex(random_bytes(16)); $db->prepare('INSERT INTO packs (id, pet, rescuer, stickers, owner, made) VALUES (?,?,?,?,?,?)')->execute([$new, $pet, clean($in['rescuer'] ?? '', 40), json_encode($meta, JSON_UNESCAPED_UNICODE), hash('sha256', $owner), time()]);
        out(['id' => $new, 'owner' => $owner], 201);
    }
    if ($do === 'list') { $r = $db->query('SELECT * FROM packs WHERE reports < 3 ORDER BY made DESC LIMIT 24')->fetchAll(); out(['packs' => array_map(fn($p) => view($db, $p, false), $r)]); }
    if ($do === 'pack') { $p = pack_row($db, $id); $open = opened($db, $id); out(view($db, $p, $open) + ['paid' => $open]); }
    if ($do === 'file') {
        $p = pack_row($db, $id); $n = (int) ($_GET['n'] ?? -1); $f = "$HOME_DIR/packs/{$p['id']}/$n.webp"; if ($n < 0 || !is_file($f)) fail('No such sticker.', 404);
        header('Content-Type: image/webp'); header('X-Content-Type-Options: nosniff');
        if ($n < FREE || opened($db, $id)) { header($n < FREE ? 'Cache-Control: public, max-age=86400' : 'Cache-Control: private, max-age=3600'); header('Content-Length: ' . filesize($f)); readfile($f); exit; }
        // closed stickers are shown small, so there is something to look at but nothing to use
        $small = "$HOME_DIR/packs/{$p['id']}/$n.small.webp";
        if (!is_file($small)) { $a = @imagecreatefromwebp($f); $b = imagecreatetruecolor(128, 128); imagealphablending($b, false); imagesavealpha($b, true); imagefill($b, 0, 0, imagecolorallocatealpha($b, 0, 0, 0, 127)); if ($a) imagecopyresampled($b, $a, 0, 0, 0, 0, 128, 128, 512, 512); imagewebp($b, $small, 60); }
        header('Cache-Control: public, max-age=86400'); readfile($small); exit;
    }
    if ($do === 'give' && $post) {   // step 1: an order, not yet paid
        $p = pack_row($db, $id); $rm = $in['rm'] ?? 0; if (!is_numeric($rm) || $rm < MIN_RM || $rm > MAX_RM) fail('Choose between RM ' . MIN_RM . ' and RM ' . MAX_RM . '.'); limit($db, $key, 'gift', GIFTS_A_DAY);
        $m = split_money((int) round($rm * 100), (string) ($in['way'] ?? '')); $gift = id(12); $t = bin2hex(random_bytes(16));
        $db->prepare("INSERT INTO gifts (id, pack, sen, fee, site, rescuer, way, state, token, made) VALUES (?,?,?,?,?,?,?,'waiting',?,?)")->execute([$gift, $p['id'], $m['total'], $m['fee'], $m['site'], $m['rescuer'], $in['way'], hash('sha256', $t), time()]);
        out(['gift' => $gift, 'token' => $t, 'split' => $m, 'test' => true], 201);
    }
    if ($do === 'testpay' && $post) {   // step 2: the pretend payment company. A real one would call step 3 itself.
        $q = $db->prepare("SELECT sen FROM gifts WHERE id=? AND state='waiting'"); $q->execute([$g = (string) ($in['gift'] ?? '')]); $sen = $q->fetchColumn(); if ($sen === false) fail('This gift is not waiting.', 409);
        $body = json_encode(['gift' => $g, 'sen' => (int) $sen, 'state' => 'paid']); out(['body' => $body, 'sign' => hash_hmac('sha256', $body, $key . 'pay')]);
    }
    if ($do === 'paid' && $post) {      // step 3: accept only a signed message for the same amount, and only once
        $body = (string) ($in['body'] ?? ''); if (!hash_equals(hash_hmac('sha256', $body, $key . 'pay'), (string) ($in['sign'] ?? ''))) fail('The payment message is not signed.', 403); $b = json_decode($body, true);
        $q = $db->prepare("UPDATE gifts SET state='paid' WHERE id=? AND sen=? AND state='waiting'"); $q->execute([$b['gift'], $b['sen']]); out(['paid' => $q->rowCount() === 1]);
    }
    if ($do === 'report' && $post) { pack_row($db, $id); limit($db, $key, 'r' . substr($id, 0, 10), 1); $db->prepare('UPDATE packs SET reports = reports + 1 WHERE id=?')->execute([$id]); out(['ok' => true]); }
    if ($do === 'remove' && $post) {
        $p = pack_row($db, $id); if (!hash_equals($p['owner'], hash('sha256', (string) ($in['owner'] ?? '')))) fail('Only the person who made this pack can remove it.', 403);
        foreach (glob("$HOME_DIR/packs/$id/*.webp") ?: [] as $f) unlink($f); @rmdir("$HOME_DIR/packs/$id"); $db->prepare('DELETE FROM packs WHERE id=?')->execute([$id]); out(['ok' => true]);
    }
    fail('Unknown request.', 404);
} catch (PDOException $e) { error_log('swm: ' . $e->getMessage()); fail('The server had a problem. Please try again.', 500); }
