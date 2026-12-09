# Datenbank-Provider "postgres" :/admin-de/konfiguration/databaseProvider/postgres

Dieser Provider stellt eine Verbindung zu einer PostgreSQL-Datenbank mit PostGIS-Erweiterung her. Er wird von Layern, Modellen und Suchprovidern genutzt, die auf Tabellen dieser Datenbank zugreifen.

Sie können die Verbindung entweder direkt über `host`, `database`, `username` und `password` angeben oder – empfohlen – über `serviceName` auf einen in der `pg_service.conf` definierten Dienst verweisen. So halten Sie die Zugangsdaten aus der Konfiguration heraus. Über `options` lassen sich zusätzliche libpq-Verbindungsparameter setzen.

## Beispiel-Konfiguration über einen Dienst (empfohlen) ::

```javascript
database.providers+ {
    uid "main_db"
    type "postgres"
    serviceName "LOCAL"
}
```

Der Provider wird über `database.providers+` aktiviert. `serviceName` verweist auf einen in der `pg_service.conf` definierten Dienst, der Host, Datenbank und Zugangsdaten enthält. So bleiben die Zugangsdaten aus der Konfiguration heraus. Die `uid` dient anderen Objekten (etwa über `dbUid`) als Verweis auf diesen Provider.

## Beispiel-Konfiguration mit direkten Zugangsdaten ::

```javascript
database.providers+ {
    uid "main_db"
    type "postgres"
    host "localhost"
    port 5432
    database "gws"
    username "gws"
    password "secret"
    schemaCacheLifeTime "3600"
}
```

Alternativ geben Sie die Verbindung direkt über `host`, `port`, `database`, `username` und `password` an. 

Um auf Tabellen zuzugreifen, liest die WebSuite deren Struktur (Spalten, Typen, Schlüssel) aus der Datenbank ein, jeweils für ein ganzes Schema auf einmal. Bei großen Datenbanken mit vielen Tabellen kann das spürbar dauern, daher werden die eingelesenen Schemata zwischengespeichert. `schemaCacheLifeTime` legt fest, wie lange:

- ohne Angabe gilt `3600`: die Schemata werden eine Stunde zwischengespeichert und danach neu eingelesen,
- bei einem anderen Wert werden die Schemata nach entsprechend vielen Sekunden neu eingelesen. Für Datenbanken, in denen häufig Tabellen angelegt oder geändert werden, wählen Sie einen kleinen Wert, etwa `60`,
- bei `0` wird jedes Schema nur einmal eingelesen und bis zum Neustart der WebSuite behalten. Neue oder geänderte Tabellen werden erst nach einem Neustart erkannt.

Da der Zwischenspeicher auch zwischen den Prozessen der WebSuite geteilt wird, kann eine Änderung bis zur doppelten Zeit von `schemaCacheLifeTime` unbemerkt bleiben.

%ref "gws.plugin.postgres.provider.Config"
