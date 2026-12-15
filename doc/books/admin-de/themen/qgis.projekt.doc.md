# QGIS-Projekt anbinden :/admin-de/themen/qgis/projekt

Wo ein QGIS-Projekt liegt und wie die WebSuite darauf zugreift, legen Sie im Block `provider` fest. Die Angaben sind überall dieselben, gleich ob das Projekt als Layer, Finder, Modell, Legende oder Druckvorlage dient oder über die Aktion [`qfieldcloud`](/admin-de/konfiguration/action/qfieldcloud) an QField ausgeliefert wird.

Die Daten hinter den Layern des Projekts (Dateien, Datenbanktabellen, externe Dienste) bleiben Sache von QGIS. Die WebSuite spricht das Projekt als Ganzes an.

## Ablage als Datei oder in der Datenbank

Liegt das Projekt als Datei vor (`.qgs` oder `.qgz`), geben Sie ihren Pfad unter `path` an:

```javascript
provider.path "/data/qgis/basiskarte.qgs"
```

Alternativ lädt die WebSuite das Projekt aus einer PostgreSQL-Datenbank, und zwar aus derselben Ablage, in die QGIS beim Speichern in PostgreSQL schreibt. `dbUid` benennt die Datenbankverbindung, `schema` und `projectName` den Ort des Projekts darin. Ohne `schema` gilt `public`:

```javascript
provider {
    dbUid "mydb"
    schema "qgis_projects"
    projectName "basiskarte"
}
```

Das ist besonders dann sinnvoll, wenn mehrere Bearbeiter an derselben Kartengrundlage arbeiten: Ein in QGIS gespeichertes Projekt liegt ohne Dateitransfer auf dem Server bereit.

## Änderungen erkennen

Ein QGIS-Projekt wird an zwei Stellen gelesen: von der WebSuite und vom QGIS-Server.

### In der WebSuite

Die WebSuite liest das Projekt beim Start ein und übernimmt daraus den Aufbau: Layerbaum, Layernamen, Maßstabsgrenzen, Ausdehnung und Druckvorlagen. Fügen Sie in QGIS zum Beispiel einen Layer hinzu, erscheint er im Client erst, wenn die WebSuite neu konfiguriert wird. Das geschieht bei einem Neustart oder, mit `withWatch true`, von selbst: Die WebSuite prüft das Projekt dann regelmäßig und lädt die Konfiguration neu, sobald sich sein Inhalt geändert hat:

```javascript
provider {
    path "/data/qgis/basiskarte.qgs"
    withWatch true
    watchFrequency "5m"
}
```

`watchFrequency` bestimmt den Abstand zwischen den Prüfungen. Ohne diese Angabe gilt `server.monitor.frequency` (Vorgabe 30 Sekunden). Die Prüfung setzt voraus, dass der Monitor läuft (`server.withMonitor`, Vorgabe `true`).

### Im QGIS-Server

Die Darstellung, etwa Symbolisierung und Beschriftung, kommt vom QGIS-Server, der geladene Projekte in einem eigenen Cache hält:

- Ein Projekt, das als **Datei** vorliegt, lädt er nach einer Änderung von selbst neu, auch ohne `withWatch`.
- Ein Projekt aus der **Datenbank** lädt er neu, sobald die WebSuite die Änderung bemerkt hat. Schalten Sie für Datenbankprojekte deshalb `withWatch` ein, sonst kann der QGIS-Server weiter den alten Stand darstellen.

## Direkter Zugriff auf die Quellen

Normalerweise rendert und durchsucht der QGIS-Server die Layer. Für einige Quellen kann die WebSuite stattdessen unmittelbar auf die Quelle zugreifen und den Umweg über QGIS sparen:

- `directRender` für Quellen, die selbst Bilder liefern (`wms`, `wmts`, `xyz`),
- `directSearch` für durchsuchbare Quellen (`wms`, `wfs`, `postgres`).

Beides verbessert die Antwortzeiten. `directSearch` ist zudem die Voraussetzung dafür, dass Werkzeuge wie die Auswahl Geometrien aus einem QGIS-Layer erhalten.

## Cache

QGIS-Projekte ändern sich in der Regel häufig. Deshalb speichern die Layer `qgis` und `qgisflat` gerenderte Kacheln standardmäßig nicht im persistenten [Cache](/admin-de/themen/karten/cache). Mit `withCache true` am Layer schalten Sie ihn ein.

%warn
Gespeicherte Kacheln werden nach einer Änderung des QGIS-Projekts nicht automatisch verworfen, auch nicht mit `withWatch`. Sie bleiben gültig, bis `cache.maxAge` abgelaufen ist (Vorgabe 7 Tage). Löschen Sie den Cache des Layers mit `gws cache drop`, damit die Änderung sofort sichtbar wird.
%end

[Legenden](/admin-de/themen/karten/legende) speichert die WebSuite unabhängig davon für die Dauer von `cacheMaxAge` (Vorgabe ein Tag). Nach einer Änderung des Projekts kann die Legende daher so lange den alten Stand zeigen.

%see
Siehe auch: [Layer/qgis](/admin-de/konfiguration/layer/qgis), [Layer/qgisflat](/admin-de/konfiguration/layer/qgisflat), [Aktion/qfieldcloud](/admin-de/konfiguration/action/qfieldcloud).
%end
