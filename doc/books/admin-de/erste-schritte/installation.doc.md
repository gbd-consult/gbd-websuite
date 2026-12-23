# Installation :/admin-de/erste-schritte/installation

Dieses Kapitel behandelt die Installation der GBD WebSuite für den produktiven Betrieb – nicht die des Betriebssystems oder von Docker.

Gegenüber dem [](/admin-de/erste-schritte/schnellstart) kommen die Punkte hinzu, die im Dauerbetrieb nötig werden: ein vollständiges Compose-Setup mit QGIS-Server und persistenten Volumes, die Absicherung über HTTPS, die Anbindung einer PostgreSQL/PostGIS-Datenbank sowie die Server-Einstellungen für Worker, Timeouts und Logging.

Die Beispiele sind so angelegt, dass Sie sie schrittweise übernehmen können; nicht jede gezeigte Option wird in jeder Installation gebraucht.

## docker-compose.yml

Ein ausführlicheres Beispiel als im [](/admin-de/erste-schritte/schnellstart). Nicht alle Optionen werden in jedem Fall benötigt; auskommentierte Zeilen sind optional.

```yaml title="docker-compose.yml"
services:
    gws:
        image: gbdconsult/gws-amd64:8.6
        container_name: gws
        user: "1000:1000"
#       restart: unless-stopped
        ports:
            - "80:80"
#           - "443:443"
        volumes:
            - /var/gws/data:/data:ro
            - /var/gws-var:/gws-var
#           - /etc/letsencrypt/live/example.com:/data/ssl:ro
        tmpfs:
            - /tmp
        environment:
#           - GWS_CONFIG=/data/config.cx
#           - PGSERVICEFILE=/data/pg_service.conf
#           - GWS_LOG_LEVEL=INFO

    qgis:
        image: gbdconsult/gbd-qgis-server-amd64:3.44
        container_name: qgis
        user: "1000:1000"
        volumes:
            - /var/gws/data:/data:ro
            - /var/gws-var:/gws-var
        tmpfs:
            - /tmp
```

## Images & Versionen

Die Images liegen unter https://hub.docker.com/u/gbdconsult, jeweils für `amd64` und `arm64`. Sie benötigen das WebSuite-Image (`gbdconsult/gws-<arch>`) und – für QGIS-Funktionen – das QGIS-Server-Image (`gbdconsult/gbd-qgis-server-<arch>`).

Ein Tag wie `8.4` zeigt stets auf den aktuellsten `8.4.x`-Stand. Releases sind nicht immer kompatibel; beim Wechsel auf eine neue Version (z. B. `8.4` → `8.5`) sind meist Anpassungen an der Konfiguration nötig.

## Volumes & Mounts

Im Beispiel werden Host-Verzeichnisse in die Container eingebunden. Bei Host-**Mounts** müssen die Verzeichnisse dem Benutzer gehören, unter dem die Container laufen; das beschreibt der folgende Abschnitt.

- **`/data`** – [Konfiguration und Daten](/admin-de/erste-schritte/konfigurationsgrundlagen) (`.qgs`, GeoTIFF …). Weder WebSuite noch QGIS müssen hierhin schreiben; meist genügt `:ro`. Für große Rasterbestände empfiehlt sich ein eigenes Mount (z. B. `/data/raster`).
- **`/gws-var`** – Cache und Datenaustausch zwischen den Containern. Beide Container müssen hierhin schreiben können.
- **`tmpfs` `/tmp`** – temporäres Verzeichnis im Arbeitsspeicher.

## Container ohne Root-Rechte

Empfohlen ist, beide Container unter einem festen, unprivilegierten Benutzer zu starten. Setzen Sie dazu bei jedem Dienst `user: "<uid>:<gid>"`, wie im Beispiel oben. Dann läuft kein Prozess in den Containern als root, auch nicht beim Start.

Legen Sie die eingebundenen Verzeichnisse vor dem ersten Start an und übergeben Sie sie diesem Benutzer. `gws-var` muss er schreiben, `data` lesen können:

    mkdir -p /var/gws/data /var/gws-var
    chown -R 1000:1000 /var/gws-var
    chmod -R a+rX /var/gws/data

Der Benutzer muss im Image nicht existieren; jede uid/gid ist möglich. Nehmen Sie am besten den Benutzer, dem die Daten auf dem Host ohnehin gehören, dann sind auch die Dateien, die die WebSuite in `gws-var` schreibt, für Sie lesbar. `GWS_UID` und `GWS_GID` werden in diesem Fall nicht ausgewertet.

Ohne `user:` startet der Container als root. Die WebSuite legt dann einen Benutzer mit `GWS_UID`/`GWS_GID` an (Vorgabe `1000`/`1000`), übergibt ihm `/gws-var` und gibt die Root-Rechte ab, bevor die Server starten; der QGIS-Container legt den Benutzer ebenso an und gibt die Root-Rechte ab. Die Server laufen also auch so nicht als root, nur der Start. Bestehende Installationen funktionieren auf diese Weise unverändert weiter.

Die Ports `80` und `443` stehen auch ohne Root-Rechte zur Verfügung: Docker erlaubt sie ab Version 20.10 jedem Prozess im eigenen Netz des Containers. Das gilt nicht mit `network_mode: host` und in Kubernetes ohne die Capability `NET_BIND_SERVICE`. Dort weichen Sie für die WebSuite mit `GWS_FRONT_HTTP_PORT` und `GWS_FRONT_HTTPS_PORT` auf Ports ab 1024 aus. Den Port des QGIS-Containers (Vorgabe `80`) setzen Sie dort mit `HTTP_PORT`, etwa `HTTP_PORT=8081`, und tragen ihn in der Konfiguration der WebSuite als `server.qgis.port` ein.

## Ports

Die WebSuite antwortet auf `80/http` und `443/https`. Ist HTTPS über hinterlegte Zertifikate aktiv, wird ein permanenter Redirect von `http` auf `https` gesetzt.

Die Ports im Container ändern Sie mit `GWS_FRONT_HTTP_PORT` und `GWS_FRONT_HTTPS_PORT` (bzw. `server.web.frontHttpPort` und `server.web.frontHttpsPort`), etwa wenn der Container ohne Root-Rechte mit `--network host` läuft und keine Ports unter 1024 öffnen darf. Die Weiterleitung von `http` auf `https` geht immer auf den Standard-Port 443; veröffentlichen Sie HTTPS nach außen auf einem anderen Port, müssen Sie die Weiterleitung selbst lösen.

%info
Manche Host-Firewalls (z. B. `ufw` unter Ubuntu) greifen bei von Docker weitergeleiteten Ports nicht – siehe [Docker-Dokumentation](https://docs.docker.com/network/packet-filtering-firewalls/).
%end

## Umgebungsvariablen

Umgebungsvariablen überschreiben stets den entsprechenden Eintrag in der Konfiguration.

| Variable | Config | Default | Beschreibung |
|---|---|---|---|
| `GWS_CONFIG` | – | `/data/config.cx` | Einstiegspunkt der Konfiguration |
| `GWS_LOG_LEVEL` | `server.log.level` | `INFO` | Log-Granularität (`ERROR`, `INFO`, `DEBUG`) |
| `PGSERVICEFILE` | – | – | Definitionsdatei benannter PostgreSQL-Verbindungen |
| `(HTTP\|HTTPS\|NO)_PROXY` | – | – | Proxy für ausgehende Anfragen |
| `GWS_UID` / `GWS_GID` | – | `1000` | UID/GID des Prozess-Users, wenn der Container als root startet |
| `GWS_FRONT_HTTP_PORT` | `server.web.frontHttpPort` | `80` | HTTP-Port des Webservers im Container |
| `GWS_FRONT_HTTPS_PORT` | `server.web.frontHttpsPort` | `443` | HTTPS-Port des Webservers im Container |
| `GWS_EXTRA_CA_BUNDLE` | - | - | PEM-Datei mit zusätzlichen CA-Zertifikaten |

Für den QGIS-Container gelten zusätzlich die [QGIS-Server-Variablen](https://docs.qgis.org/latest/en/docs/server_manual/config.html#environment-variables), u. a. `QGIS_WORKERS` (paralleles Rendern) und `PGSERVICEFILE`.

## Proxy und eigene CA-Zertifikate

In Netzen, deren Proxy TLS-Verbindungen aufbricht und mit einem eigenen Zertifikat neu signiert, schlagen ausgehende HTTPS-Anfragen der WebSuite (WMS, WMTS, Tiles, LDAP) fehl, solange der Container die CA des Proxys nicht kennt. Die WebSuite prüft Zertifikate gegen die Zertifikatsliste des Systems im Image.

Zusätzliche CA-Zertifikate geben Sie als eine PEM-Datei in `GWS_EXTRA_CA_BUNDLE` an. Beim Start hängt die WebSuite sie an die Systemliste an, schreibt das Ergebnis nach `<GWS_VAR_DIR>/config/ca-bundle.crt` und verwendet diese Datei für alle Verbindungen:

```yaml title="docker-compose.yml"
    gws:
        volumes:
            - /etc/ssl/proxy-ca.pem:/data/proxy-ca.pem:ro
        environment:
            - GWS_EXTRA_CA_BUNDLE=/data/proxy-ca.pem
            - HTTPS_PROXY=http://proxy.example.com:3128
            - HTTP_PROXY=http://proxy.example.com:3128
            - NO_PROXY=localhost,127.0.0.1,qgis,db.example.com
```

Ist die CA auf dem Host bereits installiert, können Sie stattdessen die Zertifikatsliste des Hosts über die des Images legen: `/etc/ssl/certs/ca-certificates.crt:/etc/ssl/certs/ca-certificates.crt:ro`.

Beachten Sie dabei:

- Tragen Sie in `NO_PROXY` alle internen Hosts ein, vor allem den QGIS-Container. Sonst gehen auch Anfragen an QGIS Server über den Proxy.
- Der QGIS-Container lädt entfernte Daten selbst. Er braucht eigene Proxy-Variablen und die CA, etwa über die eingehängte Zertifikatsliste des Hosts.
- Die Liste aus `GWS_EXTRA_CA_BUNDLE` gilt für Prozesse, die über den Befehl `gws` laufen, also für den Server und `docker exec ... gws ...`. Ein Skript, das Sie direkt mit `docker exec ... python3` starten, sieht sie nicht.
- Python lehnt CA-Zertifikate ohne die Erweiterung `keyUsage` ab. Ein älteres Proxy-Zertifikat ohne diese Erweiterung muss neu ausgestellt werden.

## Wichtige Konfigurationsthemen

Nicht alles ist über Umgebungsvariablen steuerbar. Die folgenden Einstellungen setzen Sie in der [Konfiguration](/admin-de/erste-schritte/konfigurationsgrundlagen):

- **Webserver & Rewrites** – die Webseite `web.site`. Die Rewrite-Regeln für Start- und Projektseite bringt sie von sich aus mit; eigene Regeln brauchen Sie nur für zusätzliche Adressen. Ein minimales Beispiel zeigt das [Einfache Projekt](/admin-de/erste-schritte/einfaches-projekt).
- **SSL** – Zertifikat und Schlüssel hinterlegen:

```cx
web.ssl {
    crt "/data/ssl/example.com.crt"
    key "/data/ssl/example.com.key"
}
```

- **QGIS-Server** – Erreichbarkeit des `qgis`-Containers:

```cx
server.qgis.host "qgis"
server.qgis.port 80
```

  Weitere Optionen: [gws.server.core.QgisConfig](/admin-de/reference/gws.server.core.QgisConfig).

- **PostgreSQL/PostGIS** – Datenbank-Provider in der Konfiguration hinterlegen:

```cx
database.providers+ {
    type postgres
    uid "mydb"
    host "db.example.com"
    port 5432
    username "bob"
    password "*****"
}
```

  Der Einsatz von `pg_service.conf` wird empfohlen.

- **Locale** – für korrekte Beschriftungen, Zahlen- und Datumsformate:

```cx
locales ["de_DE"]
```

- **Server-Einstellungen** – Worker/Threads, Timeouts, Logging und das automatische Neuladen der Konfiguration in [gws.server.core.Config](/admin-de/reference/gws.server.core.Config).

## Container steuern

Starten und Stoppen über `docker compose`:

    docker compose up -d      # starten
    docker ps                 # Status
    docker compose down       # stoppen

Befehle direkt an die Applikation senden Sie mit `docker exec`; eine Übersicht bietet die [Kommandozeilen-Referenz](/admin-de/konfiguration/cli):

    docker exec gws gws -h
