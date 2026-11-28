FROM caddy:2-alpine

COPY frontend/Caddyfile /etc/caddy/Caddyfile
COPY frontend/public/ /srv/public/
COPY frontend/src/ /srv/src/

EXPOSE 80
