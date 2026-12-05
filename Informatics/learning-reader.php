<?php
// Reuse the persistent Informatics shell while retaining readable Learning HTML.
declare(strict_types=1);
header('X-Content-Type-Options: nosniff');
$path = parse_url($_SERVER['REQUEST_URI'] ?? '', PHP_URL_PATH);
$module = preg_match('~^/informatics/research/learning/528-hz/(?:index\.html)?$~i', $path);
$canonical = '/informatics/research/learning/' . ($module ? '528-hz/' : '');
$source = file_get_contents(__DIR__ . '/research/learning/' . ($module ? '528-hz/' : '') . 'index.html');
$template = file_get_contents(__DIR__ . '/chapters/research.html');
preg_match('~<title>(.*?)</title>~s', $source, $title);
$template = preg_replace('~<title>.*?</title>~s', '<title>' . ($title[1] ?? 'Universal Learning') . '</title>', $template, 1);
$template = preg_replace('~<link\b[^>]*rel="canonical"[^>]*>~', '<link rel="canonical" href="https://universalmind.tv' . $canonical . '">', $template, 1);
if (preg_match('~<meta name="description" content="([^"]*)">~', $source, $description)) {
    $template = preg_replace('~<meta name="description" content="[^"]*">~', $description[0], $template, 1);
}
preg_match('~<main id="main">(.*?)</main>~s', $source, $content);
$template = preg_replace('~<noscript>.*?</noscript>~s', '', $template);
$readable = '<main id="learning-readable" class="research-reading-document">' . ($content[1] ?? '') . '</main>';
$template = preg_replace_callback('~(<body\b[^>]*>)~', static fn($match) => $match[1] . $readable, $template, 1);
$template = str_replace('</head>', '<style>.learning-enhanced #learning-readable{display:none}</style><script>document.documentElement.classList.add("learning-enhanced")</script></head>', $template);
header('Content-Type: text/html; charset=utf-8');
echo $template;
