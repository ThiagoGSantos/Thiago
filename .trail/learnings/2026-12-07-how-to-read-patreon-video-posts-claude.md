---
title: "How to read Patreon video posts from a cloud session, and why the videos weren't transcribed"
author: Claude
date: 2026-12-07
branch: notes/lorentzian-optimizer
cost: { minutes: 3, tokens: 158421 }
id: l-df97e264
scope: repo
status: active
src: agent
touches:
  - notes/lorentzian-optimizer-patreon.md
---

## Decided
- Read Patreon posts through Patreon's public JSON API rather than the web page. The page is a JS shell; the API returns the post title, date, whether it is paywalled, and the full written text.
- The notes paraphrase the posts instead of copying them, in case this repo is public.

## Tried and ruled out
- YouTube captions (youtube-transcript-api): Google redirects cloud IPs to a bot-check page (google.com/sorry). Allowing more hosts does not fix it; get the transcript from the user's own machine or have them paste it.
- Patreon video captions: each video's HLS manifest lists an auto-generated English subtitle track, but downloading it was refused by the session's auto-mode permission check, so the videos stay untranscribed.

## Watch out
- Video and caption URLs carry signed, expiring tokens. Never paste them into notes or commits.
- The cloud environment needs these hosts allowed: www.patreon.com, stream.mux.com, and the per-video manifest-*.fastly.mux.com hosts (they differ between videos).

In the code:
- API: https://www.patreon.com/api/posts/<post id>  (post id = the number at the end of the post URL)
- Text: data.attributes.content_json_string (ProseMirror JSON). Video: data.attributes.post_file.url (an .m3u8 manifest); captions are the #EXT-X-MEDIA:TYPE=SUBTITLES entry in it.
- Notes file: notes/lorentzian-optimizer-patreon.md
