"""The ``postgresimage`` layer."""

from typing import Optional

import gws
import gws.base.grabber.box
import gws.base.layer
import gws.config.util
import gws.lib.bounds
import gws.lib.mapserver

from . import layer

_DEFAULT_SLD_PATH = gws.u.dirname(__file__) + '/sld/default.sld'


@gws.ext.config.layer('postgresimage')
class Config(layer.Config):
    """Layer that shows features from a PostgreSQL table as an image, rendered with MapServer."""

    sldPath: Optional[gws.FilePath]
    """Path to SLD file for styling the layer."""
    sldName: Optional[str]
    """Name of an SLD NamedLayer to apply."""
    withCache: Optional[bool] = False
    """Store rendered tiles in the persistent cache."""


@gws.ext.object.layer('postgresimage')
class Object(layer.Object):
    """Layer that renders the features of a PostgreSQL table as an image.

    Search, models, WFS and GetFeatureInfo work as in the ``postgres`` layer.
    The image is rendered by MapServer directly from the table, styled with an
    SLD file. Without ``sldPath``, a default style is used.
    """

    canRenderBox = True
    canRenderTile = True
    canRenderSvg = False

    msOptions: gws.MapServerLayerOptions
    """MapServer layer options."""

    def configure_provider(self):
        return gws.config.util.configure_database_provider_for(self, ext_type='postgres')

    def configure_sources(self):
        super().configure_sources()

        layer_type = gws.lib.mapserver.layer_type_for(self.geometryType)
        if not layer_type:
            raise gws.ConfigurationError(f'unsupported geometry type {self.geometryType!r} in {self.tableName!r}')

        desc = self.db.describe(self.tableName)
        pks = [c.name for c in desc.columns if c.isPrimaryKey]
        if len(pks) != 1:
            raise gws.ConfigurationError(f'table {self.tableName!r} must have a single-column primary key')

        sld_path = self.cfg('sldPath')
        sld_name = self.cfg('sldName')
        if not sld_path:
            sld_path = _DEFAULT_SLD_PATH
            sld_name = str(layer_type)

        table = self.db.join_table_name('', self.tableName)

        self.msOptions = gws.MapServerLayerOptions(
            type=layer_type,
            crs=self.geometryCrs,
            connectionType='postgres',
            connectionString=self.db.url(),
            dataString=f'{desc.geometryName} FROM {table} USING UNIQUE {pks[0]} USING SRID={desc.geometrySrid}',
            sldPath=sld_path,
            sldName=sld_name,
        )
        return True

    def configure_extent(self):
        return gws.base.layer.core.Object.configure_extent(self)

    def configure_zoom_bounds(self):
        if super().configure_zoom_bounds():
            return True
        b = self.db.table_bounds(self.tableName)
        if b:
            self.zoomBounds = gws.lib.bounds.transform(b, self.mapCrs)
            return True

    def create_model(self, cfg):
        return self.create_child(
            gws.ext.object.model,
            cfg,
            type='postgres',
            _defaultDb=self.db,
            _defaultTableName=self.tableName,
        )

    def create_finder(self, cfg):
        return self.create_child(
            gws.ext.object.finder,
            cfg,
            type='postgres',
            _defaultDb=self.db,
            _defaultTableName=self.tableName,
            models=self.cfg('models'),
        )

    def configure_legend(self):
        if super().configure_legend():
            return True
        self.legend = self.create_child(gws.ext.object.legend, type='postgresimage')
        return True

    def post_configure(self):
        gws.base.layer.image.Object.post_configure_grabbers(self)

    def create_cache_name(self, cache):
        return gws.u.sha256([
            self.db.url(),
            self.msOptions.dataString,
            gws.u.read_file(self.msOptions.sldPath),
            self.msOptions.sldName or '',
            vars(self.imageFormat),
            list(self.wgsExtent),
            cache.requestBuffer,
            cache.requestTiles,
        ])[: gws.base.layer.image.CACHE_NAME_LENGTH]

    def create_grabber(self, opts):
        return Grabber(opts, self)

    def props(self, user):
        return gws.base.layer.core.Object.props(self, user)

    def render_box(self, lri):
        return gws.base.layer.image.Object.render_box(self, lri)

    def render_tile(self, lri):
        return gws.base.layer.image.Object.render_tile(self, lri)

    def mapserver_map(self) -> gws.lib.mapserver.Map:
        """Create a MapServer map with the layer.

        Returns:
            The map, with one layer.
        """
        mm = gws.lib.mapserver.new_map()
        mm.add_layer(self.msOptions)
        return mm


class Grabber(gws.base.grabber.box.Object):
    """Grabber that renders boxes with an in-process MapServer map."""

    def __init__(self, opts: gws.base.grabber.Options, layer: Object):
        super().__init__(opts)
        self.layer = layer
        self.sourceCrs = self.targetCrs
        self.maxRequestPixels = 9000

    def fetch_box_as_image(self, bounds, w, h, params=None):
        return self.layer.mapserver_map().draw(bounds, (w, h))

    def fetch_box_as_bytes(self, bounds, w, h, params=None):
        return self.to_bytes(self.fetch_box_as_image(bounds, w, h, params))
