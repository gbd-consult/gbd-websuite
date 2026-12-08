"""QField Cloud plugin.

This plugin emulates the QFieldCloud API, so that the QField mobile app can
download projects from GWS and synchronize edits back. The QGIS projects are
packaged according to the settings made with the QFieldSync QGIS plugin.

.. rubric:: Submodules

- ``action``: the ``qfieldcloud`` action. It receives API requests and passes each one to a new request handler.
- ``action_base``: the base class of the action. It holds the QField projects, caches their capabilities, creates packages (also in background jobs) and manages the package and cache directories.
- ``action_handler``: the request handler. It dispatches an API request to a route method, authenticates the client by token, and applies incoming deltas and file uploads. It holds the state of a single request only and accesses persistent data via the action.
- ``api``: data classes and enums mirroring the QFieldCloud API objects (``swagger.yaml``), plus a few objects used by the client that are not in the specification.
- ``auth``: the ``qfieldcloud`` authorization method, created and registered by the action. It has the fixed uid ``gws.plugin.qfieldcloud.auth``.
- ``caps``: reads the QFieldSync project and layer properties from the QGIS project and decides, per layer, whether it is packaged for editing, packaged as a base map or removed.
- ``cli``: the ``qfieldcloudPackage`` command, which creates a package into a directory.
- ``core``: the configuration and object of a single QField project.
- ``delta``: stores the deltas sent by QField with their status and the payload ids they were sent with, in a SQLite database per project.
- ``packager``: writes a package (GeoPackage data, base maps, media files, modified QGIS project).
- ``patcher``: applies changes ("deltas") and file uploads from QField to the database.

.. rubric:: Design

The action holds a list of QField projects (``core.QfcProject``), each built on
a QGIS project. For each QField project, ``caps.Parser`` creates a ``caps.Caps``
object with the layer and model map; the action caches it until the QGIS project
source changes. Packaging and patching both work on these capabilities.

The action answers requests under the raw command ``qfieldcloudApi``. A rewrite
rule maps a regular address to that command and names the GWS project::

    web.sites+ {
        rewriteRules+ {
            pattern "^/qfc/(.*)"
            target "/_/qfieldcloudApi/projectUid/my_project/$1"
        }
    }

QField users enter the resulting address (``https://example.com/qfc``) as the
server and log in with their GWS credentials. The action brings its own
authorization method; an auth provider and a session manager must be configured.
Requests other than the public status and login routes require an
``Authorization: Token ...`` header with the session token.

.. rubric:: Configuration

The plugin exposes an action of type ``qfieldcloud``. In the action config, you can define multiple ``projects``, each representing a QField project::

    actions+ {
        type "qfieldcloud"

        projects+ {
            title "My Project"
            provider.path "/path/to/file.qgs"
        }
    }

.. rubric:: Downloading data

Data flow GWS -> QField, also called "packaging".

When QField requests a package job, the action runs the packager in a background job.
In the given QGIS project, the plugin looks for Postgres layers marked as "offline editable", fetches their data and writes each table into a GeoPackage file. A modified QGIS project file is also created, pointing to the GeoPackage layers instead of the original Postgres layers. Layers marked "remove" are removed from the project, and empty layer groups are dropped. Layers without a QFieldSync action are handled as in QFieldSync: Postgres layers with a plain table name are offline editable, other Postgres layers (e.g. SQL queries) are removed, layers of other providers are left unchanged.

For each offline table, a Model can be configured to customize field selection and data filtering. Models are defined in the project configuration and matched by table name. By default, the plugin uses a generic Postgres model that includes all fields and all features.

Base map layers (a map theme or a single layer, as selected in QFieldSync) are rendered through QGIS into a single raster image covering the area of interest at the configured maximum zoom level. The rendered images are cached in the project cache directory for ``mapCacheLifeTime``.

Directories listed in the QFieldSync attachment, data and copy settings are added to the package as media files.

.. rubric:: Uploading data

Data flow QField -> GWS, also called "patching".

For each incoming "delta" payload from QField, the plugin extracts the created, updated and deleted features and passes them to the respective Model. The Model is responsible for applying the changes to the Postgres database.

A payload is applied all together or not at all: all changes run in one transaction, which is rolled back if any change fails, including changes for unknown layers and updates or deletions of features that do not exist. All models of a QField project must use the same database provider: the configured models and the QGIS layers marked as "offline editable" must refer to the same database connection, otherwise changes from QField are rejected.

If a payload fails, the request is answered with status 409. QField then keeps the changes on the device, and the user can push them again once the problem is fixed.

Deltas are identified by their content (a hash of the user and the delta), not by the payload id: QField may push the same deltas again under a new payload id, and merges later edits of a feature into a waiting delta. A delta that has already been applied is skipped, a delta that is new, has changed or failed before is applied.

The deltas are stored with their status in ``deltas.sqlite`` in the project directory, together with the payload ids they were pushed with, so that QField can poll the status of a payload and show the upload history. They are kept for ``deltaLifeTime``. A delta that stays pending for more than 5 minutes (e.g. after a server crash) counts as failed.

.. rubric:: File uploads

If a Model supports file uploads, it should contain a virtual file field with ``nameColumn`` and ``contentColumn``::

    actions+ {
        type "qfieldcloud"

        projects+ {
            title "My Project"
            provider.path "/path/to/file.qgs"

            models+ {
                type "postgres"
                ...
                fields+ {
                    type "file"
                    name "virtual_file_field"
                    contentColumn "file_content"
                    nameColumn "file_name"
                }
            }
        }
    }

QField sends uploads in two steps: first, the file path is included along with the feature changes in the delta payload. Later, the actual file content is uploaded in a separate request. The plugin matches the file content to the respective feature based on the ``nameColumn`` value and writes it into ``contentColumn``. If no feature refers to the file, the upload is answered with status 404, and QField drops the file.

.. rubric:: File downloads

Uploaded files stay on the server unless the file field is listed in ``syncFiles``. A listed field is sent to every user who can read it::

    projects+ {
        ...
        syncFiles+ { field "virtual_photo" }
        syncFiles+ { field "virtual_scan" useBlob true }
    }

The field name must match exactly one file field in the project models.

By default, the content is written into the package as a file, under the path stored in the ``nameColumn``. The QGIS layer needs an "Attachment" widget on the ``nameColumn``.

With ``useBlob``, the content is written into the GeoPackage, into a binary column named after the ``contentColumn``. QField sends all attributes of a feature back with every change of the feature, so the blob is transferred again on each edit. QField cannot display binary columns directly; an HTML widget in the QGIS form can show an image as a data URL::

    <img src=expression.evaluate("'data:image/jpeg;base64,' || to_base64(scan_content)")>

New files are still taken through an "Attachment" widget on the ``nameColumn`` and uploaded as described above.

.. rubric:: Extending

Override the packager, patcher and handler classes to customize packaging, patching and request handling.
In your custom action class, override ``get_packager()``, ``get_patcher()`` and ``get_handler()`` methods to return your custom classes.
Route methods of a custom handler are marked with the ``action_handler.route`` decorator.

Example::

    import gws.plugin.qfieldcloud.action
    import gws.plugin.qfieldcloud.action_handler
    import gws.plugin.qfieldcloud.patcher

    class MyPatcher(gws.plugin.qfieldcloud.patcher.Object):
        def perform_operations_for_model(self, me, ops):
            ...
            super().perform_operations_for_model(me, ops)

    class MyHandler(gws.plugin.qfieldcloud.action_handler.Handler):
        @gws.plugin.qfieldcloud.action_handler.route('GET api/v1/status')
        def on_get_status(self):
            ...
            return super().on_get_status()

    class MyAction(gws.plugin.qfieldcloud.action.Object):
        def get_patcher(self):
            return MyPatcher()

        def get_handler(self):
            return MyHandler(self)
"""

from . import (
    action,
    packager,
    patcher,
    caps,
)

__all__ = [
    'action',
    'packager',
    'patcher',
    'caps',
]
