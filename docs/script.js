// TensorLang web — interacción de la página.
// La flecha lateral abre/cierra el panel con contribuyentes,
// versión y enlace a GitHub. Los botones de Documentación y
// Descarga son enlaces normales (<a href>), no necesitan JS.

var toggle = document.getElementById("sidebar-toggle");
var sidebar = document.getElementById("sidebar");

if (toggle && sidebar) {
  toggle.addEventListener("click", function () {
    sidebar.classList.toggle("abierto");
    var abierto = sidebar.classList.contains("abierto");
    toggle.textContent = abierto ? "◀" : "▶";
  });
}

var anio = document.getElementById("anio");
if (anio) {
  anio.textContent = String(new Date().getFullYear());
}
