# Layer "postgresimage" :/admin-de/konfiguration/layer/postgresimage

Ein `postgresimage`-Layer stellt die Geometrien einer Tabelle einer PostgreSQL/PostGIS-Datenbank als Bild dar. Die Daten werden auf dem Server mit MapServer gezeichnet, statt als Features an den Client gesendet zu werden. Suche, Objektinformation, Datenmodelle und WFS funktionieren wie beim [`postgres`-Layer](/admin-de/konfiguration/layer/postgres); zusätzlich kann der Layer in WMS- und WMTS-Diensten veröffentlicht werden.

## Beispiel-Konfiguration ::

```javascript
map.layers+ {
    title "Stadtbezirke"
    type "postgresimage"
    tableName "edit.district"
    sldPath "/data/styles/district.sld"
    sldName "district"
}
```

`tableName` benennt die Tabelle im Format `schema.tabelle`; sie braucht einen Primärschlüssel aus einer Spalte. Die Darstellung bestimmt eine SLD-Datei (Styled Layer Descriptor): `sldPath` ist der Pfad zur Datei, `sldName` der Name des `NamedLayer`-Elements darin. Die Regeln (`Rule`) können mit Filtern nach Attributwerten unterscheiden; Bildsymbole werden als `ExternalGraphic` mit dem absoluten Pfad einer lokalen PNG- oder SVG-Datei angegeben; URLs und relative Pfade werden abgelehnt. Die Legende zeigt einen Eintrag je Regel, beschriftet mit dem `Name` der Regel. Die Größe der Symbole in der Legende (Standard 25 x 25 Pixel) stellen Sie mit `legend { type "postgresimage" options { keyWidth 40 keyHeight 20 } }` ein.

Ohne `sldPath` verwendet der Layer einen Standardstil: halbtransparente blaue Punkte, Linien oder Flächen, je nach Geometrietyp der Tabelle.

Gerenderte Kacheln werden standardmäßig nicht im persistenten Cache gespeichert; mit `withCache true` schalten Sie den Cache ein.

%ref "gws.plugin.postgres.imagelayer.Config"
%demo "postgres_image"
